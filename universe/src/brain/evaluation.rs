use super::*;

pub fn evaluate_brain(organism: &mut OrganismState, scratch: &mut BrainScratch) -> u64 {
    let mut synapse_ops = 0;
    let action_bias_values = &organism.genome.brain.action_biases;
    let brain = &mut organism.life.brain;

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
        synapse_ops += accumulate_inter_inputs(
            inter_edges,
            sensory.neuron.activation,
            &mut scratch.inter_inputs,
        );
        synapse_ops +=
            accumulate_action_inputs(action_edges, sensory.neuron.activation, &mut action_inputs);
    }
    for inter in &brain.inter {
        let (inter_edges, _) = inter.synapses.split_at(inter.action_synapse_start);
        synapse_ops += accumulate_inter_inputs(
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
        synapse_ops +=
            accumulate_action_inputs(action_edges, inter.neuron.activation, &mut action_inputs);
    }
    #[cfg(feature = "profiling")]
    profiling::record_brain_stage(BrainStage::ActionAccumulation, stage_started.elapsed());

    #[cfg(feature = "profiling")]
    let stage_started = Instant::now();
    for (idx, input) in action_inputs.iter_mut().enumerate() {
        *input += action_bias_values[idx];
    }
    set_motor_activations(brain, action_inputs);
    #[cfg(feature = "profiling")]
    profiling::record_brain_stage(BrainStage::ActionActivationResolve, stage_started.elapsed());

    synapse_ops
}

pub fn set_motor_activations(brain: &mut BrainState, inputs: [f32; ACTION_COUNT]) {
    let [thrust, yaw, pitch, mouth, reproduce] = inputs;
    let scale = (yaw * yaw + pitch * pitch).sqrt().max(1.0);
    let bounded = [
        thrust.clamp(0.0, 1.0),
        yaw / scale,
        pitch / scale,
        mouth.clamp(-1.0, 1.0),
        reproduce.clamp(0.0, 1.0),
    ];
    for (neuron, activation) in brain.action.iter_mut().zip(bounded) {
        neuron.activation = activation;
    }
}

fn accumulate_inter_inputs(
    edges: &[SynapseEdge],
    source_activation: f32,
    inter_inputs: &mut [f32],
) -> u64 {
    if source_activation == 0.0 {
        return 0;
    }
    let mut synapse_ops = 0;
    for edge in edges {
        let Some(idx) = edge.post_neuron_id.inter_index(inter_inputs.len()) else {
            continue;
        };
        inter_inputs[idx] += source_activation * edge.weight;
        synapse_ops += 1;
    }
    synapse_ops
}

fn accumulate_action_inputs(
    edges: &[SynapseEdge],
    source_activation: f32,
    action_inputs: &mut [f32; ACTION_COUNT],
) -> u64 {
    if source_activation == 0.0 {
        return 0;
    }
    let mut synapse_ops = 0;
    for edge in edges {
        let Some(idx) = edge.post_neuron_id.action_index() else {
            continue;
        };
        action_inputs[idx] += source_activation * edge.weight;
        synapse_ops += 1;
    }
    synapse_ops
}
