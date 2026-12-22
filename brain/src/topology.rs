use crate::genome::{SYNAPSE_STRENGTH_MAX, SYNAPSE_STRENGTH_MIN};
use types::{ActionType, BrainState, NeuronId, SensoryReceptor, SynapseEdge};

const MAX_SENSORY: usize = SensoryReceptor::count(types::MAX_VISUAL_RECEPTORS) as usize;
pub const ACTION_COUNT: usize = ActionType::ALL.len();
pub const ACTION_COUNT_U32: u32 = ACTION_COUNT as u32;
use types::{action_neuron_id, inter_neuron_id};
pub use types::{ACTION_NEURON_ID_BASE as ACTION_ID_BASE, INTER_NEURON_ID_BASE as INTER_ID_BASE};

pub(crate) fn constrain_weight(weight: f32) -> f32 {
    if weight == 0.0 {
        return SYNAPSE_STRENGTH_MIN;
    }
    weight.signum()
        * weight
            .abs()
            .clamp(SYNAPSE_STRENGTH_MIN, SYNAPSE_STRENGTH_MAX)
}

pub(crate) fn refresh_action_synapse_starts_and_count(brain: &mut BrainState) {
    let mut total = 0;
    let mut split = |edges: &[SynapseEdge]| {
        debug_assert!(
            edges
                .windows(2)
                .all(|pair| pair[0].post_neuron_id <= pair[1].post_neuron_id),
            "outgoing synapses must stay sorted by post_neuron_id"
        );
        total += edges.len();
        edges.partition_point(|edge| edge.post_neuron_id.0 < ACTION_ID_BASE)
    };
    for neuron in &mut brain.sensory {
        neuron.action_synapse_start = split(&neuron.synapses);
    }
    for neuron in &mut brain.inter {
        neuron.action_synapse_start = split(&neuron.synapses);
    }
    brain.synapse_count = total as u32;
}

pub fn valid_brain_layout(brain: &BrainState) -> bool {
    let count = brain.inter.len();
    if count > types::MAX_INTER_NEURONS as usize
        || brain.sensory.len() > MAX_SENSORY
        || brain.action.len() != ACTION_COUNT
        || brain.sensory_mean_activation.len() != brain.sensory.len()
        || brain.inter_mean_activation.len() != count
        || brain.action_mean_activation.len() != ACTION_COUNT
        || !brain
            .sensory_mean_activation
            .iter()
            .chain(&brain.inter_mean_activation)
            .chain(&brain.action_mean_activation)
            .all(|a| a.is_finite())
    {
        return false;
    }
    let valid_edges = |pre, edges: &[SynapseEdge], split| {
        split <= edges.len()
            && edges
                .windows(2)
                .all(|w| w[0].post_neuron_id < w[1].post_neuron_id)
            && edges.iter().enumerate().all(|(i, edge)| {
                edge.pre_neuron_id == pre
                    && edge.weight.is_finite()
                    && edge.eligibility.is_finite()
                    && edge.pending_coactivation.is_finite()
                    && if i < split {
                        edge.post_neuron_id.inter_index(count).is_some()
                    } else {
                        edge.post_neuron_id.action_index().is_some()
                    }
            })
    };
    let mut total = 0;
    for (i, sensory) in brain.sensory.iter().enumerate() {
        let n = &sensory.neuron;
        if n.neuron_id != NeuronId(i as u32)
            || n.neuron_type != types::NeuronType::Sensory
            || !n.activation.is_finite()
            || !valid_edges(n.neuron_id, &sensory.synapses, sensory.action_synapse_start)
        {
            return false;
        }
        total += sensory.synapses.len();
    }
    for (i, inter) in brain.inter.iter().enumerate() {
        let n = &inter.neuron;
        if n.neuron_id != inter_neuron_id(i as u32)
            || n.neuron_type != types::NeuronType::Inter
            || !n.activation.is_finite()
            || !n.bias.is_finite()
            || !inter.state.is_finite()
            || !(0.0..=1.0).contains(&inter.alpha)
            || !valid_edges(n.neuron_id, &inter.synapses, inter.action_synapse_start)
        {
            return false;
        }
        total += inter.synapses.len();
    }
    total == brain.synapse_count as usize
        && brain.action.iter().enumerate().all(|(i, a)| {
            a.neuron_id == action_neuron_id(i)
                && a.action_type == ActionType::ALL[i]
                && match a.action_type {
                    ActionType::Thrust | ActionType::Reproduce => {
                        (0.0..=1.0).contains(&a.activation)
                    }
                    _ => (-1.0..=1.0).contains(&a.activation),
                }
        })
}
