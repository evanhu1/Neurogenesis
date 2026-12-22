use crate::genome::{SYNAPSE_STRENGTH_MAX, SYNAPSE_STRENGTH_MIN};
use types::{ActionType, BrainState, NeuronId, SensoryReceptor, SynapseEdge};

pub const SENSORY_COUNT: u32 = SensoryReceptor::TOTAL_NEURON_COUNT;
pub const ACTION_COUNT: usize = ActionType::ALL.len();
pub const ACTION_COUNT_U32: u32 = ACTION_COUNT as u32;
// Single source of truth for the wire-visible neuron-ID layout lives in
// types; these are local aliases, not independent definitions.
pub const INTER_ID_BASE: u32 = types::INTER_NEURON_ID_BASE;
pub const ACTION_ID_BASE: u32 = types::ACTION_NEURON_ID_BASE;

pub(crate) use types::inter_neuron_id;

pub fn action_index(action: ActionType) -> usize {
    ActionType::ALL
        .iter()
        .position(|candidate| *candidate == action)
        .expect("idle has no action neuron")
}

pub(crate) fn action_neuron_id(index: usize) -> NeuronId {
    NeuronId(ACTION_ID_BASE + index as u32)
}

pub(crate) fn is_sensory_id(id: NeuronId) -> bool {
    id.0 < SENSORY_COUNT
}

pub(crate) fn is_inter_id(id: NeuronId, num_neurons: u32) -> bool {
    (INTER_ID_BASE..INTER_ID_BASE + num_neurons).contains(&id.0)
}

pub(crate) fn is_action_id(id: NeuronId) -> bool {
    (ACTION_ID_BASE..ACTION_ID_BASE + ACTION_COUNT_U32).contains(&id.0)
}

pub(crate) fn inter_index(id: NeuronId, num_neurons: usize) -> Option<usize> {
    let idx = id.0.checked_sub(INTER_ID_BASE)? as usize;
    (idx < num_neurons).then_some(idx)
}

pub(crate) fn action_array_index(id: NeuronId) -> Option<usize> {
    let idx = id.0.checked_sub(ACTION_ID_BASE)? as usize;
    (idx < ACTION_COUNT).then_some(idx)
}

pub(crate) fn constrain_weight(weight: f32) -> f32 {
    if weight == 0.0 {
        return SYNAPSE_STRENGTH_MIN;
    }
    weight.signum()
        * weight
            .abs()
            .clamp(SYNAPSE_STRENGTH_MIN, SYNAPSE_STRENGTH_MAX)
}

/// Recomputes every sensory and inter neuron's `action_synapse_start` and
/// refreshes `synapse_count`. Called at birth and from the runtime prune
/// path; allocation-free.
pub(crate) fn refresh_action_synapse_starts_and_count(brain: &mut BrainState) {
    let mut total_synapses = 0usize;
    for sensory_neuron in brain.sensory.iter_mut() {
        debug_assert_sorted_by_post_neuron_id(&sensory_neuron.synapses);
        sensory_neuron.action_synapse_start = sensory_neuron
            .synapses
            .partition_point(|edge| edge.post_neuron_id.0 < ACTION_ID_BASE);
        total_synapses += sensory_neuron.synapses.len();
    }

    for inter_neuron in brain.inter.iter_mut() {
        debug_assert_sorted_by_post_neuron_id(&inter_neuron.synapses);
        inter_neuron.action_synapse_start = inter_neuron
            .synapses
            .partition_point(|edge| edge.post_neuron_id.0 < ACTION_ID_BASE);
        total_synapses += inter_neuron.synapses.len();
    }

    brain.synapse_count = total_synapses as u32;
}

pub(crate) fn debug_assert_sorted_by_post_neuron_id(edges: &[SynapseEdge]) {
    debug_assert!(
        edges
            .windows(2)
            .all(|pair| pair[0].post_neuron_id <= pair[1].post_neuron_id),
        "outgoing synapses must stay sorted by post_neuron_id"
    );
}

/// Check the cached splits and indices that the evaluation and plasticity
/// loops use directly. A malformed file must fail at load, before the first tick.
pub fn valid_brain_layout(brain: &BrainState) -> bool {
    let count = brain.inter.len();
    if count > (ACTION_ID_BASE - INTER_ID_BASE) as usize
        || brain.sensory.len() > SENSORY_COUNT as usize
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
                        is_inter_id(edge.post_neuron_id, count as u32)
                    } else {
                        is_action_id(edge.post_neuron_id)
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
                && a.logit.is_finite()
        })
}
