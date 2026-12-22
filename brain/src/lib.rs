mod evaluation;
mod expression;
pub mod genome;
mod plasticity;
mod topology;
pub use plasticity::{
    apply_runtime_weight_updates, compute_pending_coactivations, learning_rate_at_age,
};
#[cfg(feature = "profiling")]
pub use types::profiling;

use crate::genome::inter_alpha_from_log_time_constant;
#[cfg(feature = "profiling")]
use crate::profiling::BrainStage;
use crate::topology::{
    action_neuron_id, constrain_weight, inter_index, inter_neuron_id,
    refresh_action_synapse_starts_and_count,
};
#[cfg(feature = "profiling")]
use std::time::Instant;
use types::{
    ActionNeuronState, ActionType, BrainState, InterNeuronState, NeuronId, NeuronState, NeuronType,
    OrganismGenome, OrganismState, SensoryNeuronState, SensoryReceptor, SynapseEdge, SynapseGene,
};

pub use crate::topology::{
    action_index, valid_brain_layout, ACTION_COUNT, ACTION_COUNT_U32, ACTION_ID_BASE,
    INTER_ID_BASE, SENSORY_COUNT,
};
pub use evaluation::{action_weights, evaluate_brain, sample_action_from_logits};
pub use expression::{express_genome, make_action_neuron, make_sensory_neuron};

const MIN_ACTION_TEMPERATURE: f32 = 1.0e-6;
pub(crate) const EXPLICIT_IDLE_LOGIT_BIAS: f32 = -0.01;

#[inline(always)]
pub(crate) fn fast_tanh(x: f32) -> f32 {
    if x >= 4.97 {
        return 1.0;
    }
    if x <= -4.97 {
        return -1.0;
    }
    let x2 = x * x;
    let num = x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)));
    let den = 135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0));
    num / den
}

#[derive(Debug, Default)]
pub struct BrainEvaluation {
    pub action_logits: [f32; ACTION_COUNT],
    pub synapse_ops: u64,
}

pub struct BrainScratch {
    pub(crate) inter_inputs: Vec<f32>,
    pub(crate) prev_inter: Vec<f32>,
    pub(crate) inter_activations: Vec<f32>,
}

impl BrainScratch {
    pub fn new() -> Self {
        Self {
            inter_inputs: Vec::with_capacity(32),
            prev_inter: Vec::with_capacity(32),
            inter_activations: Vec::with_capacity(32),
        }
    }

    fn prepare_inter_buffers(&mut self, brain: &BrainState) {
        self.inter_inputs.clear();
        self.inter_inputs
            .extend(brain.inter.iter().map(|inter| inter.neuron.bias));
        self.prev_inter.clear();
        self.prev_inter
            .extend(brain.inter.iter().map(|inter| inter.neuron.activation));
    }
}

impl Default for BrainScratch {
    fn default() -> Self {
        Self::new()
    }
}
