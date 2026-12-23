use super::*;

pub(super) fn evaluate(
    brain: &mut BrainState,
    senses: &Senses,
    scratch: &mut BrainScratch,
) -> Drives {
    #[cfg(feature = "profiling")]
    let stage_started = Instant::now();
    for sensory in &mut brain.sensory {
        sensory.neuron.activation = match sensory.receptor {
            SensoryReceptor::Vision { receptor, channel } => {
                senses.sight[receptor as usize][channel as usize]
            }
            SensoryReceptor::Energy => senses.energy,
            SensoryReceptor::Health => senses.health,
        };
    }
    #[cfg(feature = "profiling")]
    profiling::record_brain_stage(BrainStage::SensoryEncoding, stage_started.elapsed());

    #[cfg(feature = "profiling")]
    let stage_started = Instant::now();
    scratch.prepare_inter_buffers(brain);
    #[cfg(feature = "profiling")]
    profiling::record_brain_stage(BrainStage::InterSetup, stage_started.elapsed());

    let mut action_inputs = [0.0; ACTION_COUNT];

    #[cfg(feature = "profiling")]
    let stage_started = Instant::now();
    for sensory in &brain.sensory {
        if sensory.neuron.activation == 0.0 {
            continue;
        }
        let (inter_edges, action_edges) = sensory.synapses.split_at(sensory.action_synapse_start);
        accumulate_inter_inputs(
            inter_edges,
            sensory.neuron.activation,
            &mut scratch.inter_inputs,
        );

        accumulate_action_inputs(action_edges, sensory.neuron.activation, &mut action_inputs);
    }
    for inter in &brain.inter {
        let (inter_edges, _) = inter.synapses.split_at(inter.action_synapse_start);
        accumulate_inter_inputs(
            inter_edges,
            inter.neuron.activation,
            &mut scratch.inter_inputs,
        );
    }
    #[cfg(feature = "profiling")]
    profiling::record_brain_stage(BrainStage::InterAccumulation, stage_started.elapsed());

    #[cfg(feature = "profiling")]
    let stage_started = Instant::now();
    for (idx, neuron) in brain.inter.iter_mut().enumerate() {
        let alpha = neuron.alpha;
        neuron.state = (1.0 - alpha) * neuron.state + alpha * scratch.inter_inputs[idx];
        neuron.neuron.activation = super::fast_tanh(neuron.state);
    }
    #[cfg(feature = "profiling")]
    profiling::record_brain_stage(BrainStage::InterActivation, stage_started.elapsed());

    #[cfg(feature = "profiling")]
    let stage_started = Instant::now();
    for inter in &brain.inter {
        let (_, action_edges) = inter.synapses.split_at(inter.action_synapse_start);

        accumulate_action_inputs(action_edges, inter.neuron.activation, &mut action_inputs);
    }
    #[cfg(feature = "profiling")]
    profiling::record_brain_stage(BrainStage::ActionAccumulation, stage_started.elapsed());

    #[cfg(feature = "profiling")]
    let stage_started = Instant::now();
    for (input, action) in action_inputs.iter_mut().zip(&brain.action) {
        *input += action.bias;
    }
    let drives = bounded(action_inputs);
    for (action, drive) in brain.action.iter_mut().zip(drives) {
        action.activation = drive;
    }
    #[cfg(feature = "profiling")]
    profiling::record_brain_stage(BrainStage::ActionActivationResolve, stage_started.elapsed());

    drives
}

fn accumulate_inter_inputs(
    edges: &[SynapseEdge],
    source_activation: f32,
    inter_inputs: &mut [f32],
) {
    if source_activation == 0.0 {
        return;
    }
    for edge in edges {
        let Some(idx) = edge.post_neuron_id.inter_index(inter_inputs.len()) else {
            continue;
        };
        inter_inputs[idx] += source_activation * edge.weight;
    }
}

fn accumulate_action_inputs(
    edges: &[SynapseEdge],
    source_activation: f32,
    action_inputs: &mut [f32; ACTION_COUNT],
) {
    if source_activation == 0.0 {
        return;
    }
    for edge in edges {
        let Some(idx) = edge.post_neuron_id.action_index() else {
            continue;
        };
        action_inputs[idx] += source_activation * edge.weight;
    }
}
