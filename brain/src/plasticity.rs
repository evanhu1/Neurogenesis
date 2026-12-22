use crate::fast_tanh;
use crate::BrainScratch;

#[cfg(feature = "profiling")]
use crate::profiling::{self, BrainStage};
use crate::topology::{
    action_array_index, constrain_weight, inter_index, refresh_action_synapse_starts_and_count,
    ACTION_COUNT,
};
#[cfg(feature = "profiling")]
use std::time::Instant;
use types::{BrainState, OrganismState, SynapseEdge};

const PLASTIC_WEIGHT_DECAY: f32 = 0.001;
const SYNAPSE_PRUNE_INTERVAL_TICKS: u64 = 10;
const PRUNE_ELIGIBILITY_MULTIPLIER: f32 = 2.0;
const ACTIVATION_MEAN_ALPHA: f32 = 0.05;

struct PlasticityStepParams {
    eta: f32,
    eligibility_retention: f32,
    max_weight_delta_per_tick: f32,
    should_prune: bool,
    weight_prune_threshold: f32,
}

fn action_activation(logit: f32) -> f32 {
    fast_tanh(logit)
}

pub fn compute_pending_coactivations(organism: &mut OrganismState, scratch: &mut BrainScratch) {
    let effective_eta = organism.genome.plasticity.hebb_eta_gain.max(0.0)
        * learning_rate_scale_at_age(&organism.genome, organism.age_turns + 1);

    #[cfg(feature = "profiling")]
    let stage_started = Instant::now();
    let brain = &mut organism.brain;

    debug_assert_eq!(brain.sensory_mean_activation.len(), brain.sensory.len());
    debug_assert_eq!(brain.inter_mean_activation.len(), brain.inter.len());
    debug_assert_eq!(brain.action_mean_activation.len(), brain.action.len());

    bootstrap_means(brain);
    #[cfg(feature = "profiling")]
    profiling::record_brain_stage(BrainStage::PlasticitySetup, stage_started.elapsed());

    if effective_eta > 0.0 {
        scratch.inter_activations.clear();
        scratch
            .inter_activations
            .extend(brain.inter.iter().map(|inter| inter.neuron.activation));
        let mut action_activations = [0.0_f32; ACTION_COUNT];
        for (slot, action) in action_activations.iter_mut().zip(brain.action.iter()) {
            *slot = action_activation(action.logit);
        }
        let sensory_means = &brain.sensory_mean_activation;
        let inter_means = &brain.inter_mean_activation;
        let action_means = &brain.action_mean_activation;

        #[cfg(feature = "profiling")]
        let stage_started = Instant::now();
        for (sensory_idx, sensory) in brain.sensory.iter_mut().enumerate() {
            let pre_signal = sensory.neuron.activation;
            let pre_mean = sensory_means[sensory_idx];
            compute_pending_edge_coactivations(
                &mut sensory.synapses,
                sensory.action_synapse_start,
                pre_signal,
                pre_mean,
                pre_signal,
                &scratch.inter_activations,
                inter_means,
                &action_activations,
                action_means,
            );
        }
        #[cfg(feature = "profiling")]
        profiling::record_brain_stage(BrainStage::PlasticitySensoryTuning, stage_started.elapsed());

        #[cfg(feature = "profiling")]
        let stage_started = Instant::now();
        debug_assert_eq!(scratch.prev_inter.len(), brain.inter.len());
        for (pre_idx, inter) in brain.inter.iter_mut().enumerate() {
            let pre_prev = scratch.prev_inter[pre_idx];
            let pre_current = scratch.inter_activations[pre_idx];
            let pre_mean = inter_means[pre_idx];
            compute_pending_edge_coactivations(
                &mut inter.synapses,
                inter.action_synapse_start,
                pre_prev,
                pre_mean,
                pre_current,
                &scratch.inter_activations,
                inter_means,
                &action_activations,
                action_means,
            );
        }
        #[cfg(feature = "profiling")]
        profiling::record_brain_stage(BrainStage::PlasticityInterTuning, stage_started.elapsed());
    }

    update_activation_means(brain);
}

fn bootstrap_means(brain: &mut BrainState) {
    if brain.means_initialized {
        return;
    }
    for (mean, sensory) in brain
        .sensory_mean_activation
        .iter_mut()
        .zip(brain.sensory.iter())
    {
        *mean = sensory.neuron.activation;
    }
    for (mean, inter) in brain
        .inter_mean_activation
        .iter_mut()
        .zip(brain.inter.iter())
    {
        *mean = inter.neuron.activation;
    }
    for (mean, action) in brain
        .action_mean_activation
        .iter_mut()
        .zip(brain.action.iter())
    {
        *mean = action_activation(action.logit);
    }
    brain.means_initialized = true;
}

fn update_activation_means(brain: &mut BrainState) {
    let retention = 1.0 - ACTIVATION_MEAN_ALPHA;
    for (mean, sensory) in brain
        .sensory_mean_activation
        .iter_mut()
        .zip(brain.sensory.iter())
    {
        *mean = retention * *mean + ACTIVATION_MEAN_ALPHA * sensory.neuron.activation;
    }
    for (mean, inter) in brain
        .inter_mean_activation
        .iter_mut()
        .zip(brain.inter.iter())
    {
        *mean = retention * *mean + ACTIVATION_MEAN_ALPHA * inter.neuron.activation;
    }
    for (mean, action) in brain
        .action_mean_activation
        .iter_mut()
        .zip(brain.action.iter())
    {
        *mean = retention * *mean + ACTIVATION_MEAN_ALPHA * action_activation(action.logit);
    }
}

fn should_prune_synapses(age_turns: u64, age_of_maturity: u32) -> bool {
    let maturity_ticks = u64::from(age_of_maturity);
    age_turns >= maturity_ticks && age_turns.is_multiple_of(SYNAPSE_PRUNE_INTERVAL_TICKS)
}

pub fn apply_runtime_weight_updates(organism: &mut OrganismState) {
    #[cfg(feature = "profiling")]
    let stage_started = Instant::now();

    let params = PlasticityStepParams::from_organism(organism);

    #[cfg(feature = "profiling")]
    profiling::record_brain_stage(BrainStage::PlasticitySetup, stage_started.elapsed());

    if params.eta == 0.0 {
        return;
    }

    #[cfg(feature = "profiling")]
    let stage_started = Instant::now();
    for sensory in &mut organism.brain.sensory {
        apply_edge_weight_update_and_fold_pending(&mut sensory.synapses, &params);
    }
    #[cfg(feature = "profiling")]
    profiling::record_brain_stage(BrainStage::PlasticitySensoryTuning, stage_started.elapsed());

    #[cfg(feature = "profiling")]
    let stage_started = Instant::now();
    for inter in &mut organism.brain.inter {
        apply_edge_weight_update_and_fold_pending(&mut inter.synapses, &params);
    }
    #[cfg(feature = "profiling")]
    profiling::record_brain_stage(BrainStage::PlasticityInterTuning, stage_started.elapsed());

    if params.should_prune {
        #[cfg(feature = "profiling")]
        let stage_started = Instant::now();
        prune_low_weight_synapses(&mut organism.brain, params.weight_prune_threshold);
        #[cfg(feature = "profiling")]
        profiling::record_brain_stage(BrainStage::PlasticityPrune, stage_started.elapsed());
    }
}

pub(crate) fn learning_rate_scale(organism: &OrganismState) -> f32 {
    learning_rate_scale_at_age(&organism.genome, organism.age_turns)
}

fn learning_rate_scale_at_age(genome: &types::OrganismGenome, age_turns: u64) -> f32 {
    let is_mature = age_turns >= u64::from(genome.lifecycle.age_of_maturity);
    if is_mature {
        1.0
    } else {
        genome.plasticity.juvenile_eta_scale.max(0.0)
    }
}

impl PlasticityStepParams {
    fn from_organism(organism: &OrganismState) -> Self {
        let eta = organism.genome.plasticity.hebb_eta_gain.max(0.0) * learning_rate_scale(organism);

        Self {
            eta,
            eligibility_retention: organism
                .genome
                .plasticity
                .eligibility_retention
                .clamp(0.0, 1.0),
            max_weight_delta_per_tick: organism
                .genome
                .plasticity
                .max_weight_delta_per_tick
                .max(0.0),
            should_prune: should_prune_synapses(
                organism.age_turns,
                organism.genome.lifecycle.age_of_maturity,
            ),
            weight_prune_threshold: organism.genome.plasticity.synapse_prune_threshold.max(0.0),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_pending_edge_coactivations(
    edges: &mut [SynapseEdge],
    action_synapse_start: usize,
    inter_pre_signal: f32,
    inter_pre_mean: f32,
    action_pre_signal: f32,
    inter_activations: &[f32],
    inter_means: &[f32],
    action_activations: &[f32],
    action_means: &[f32],
) {
    let (inter_edges, action_edges) = edges.split_at_mut(action_synapse_start);

    let pre_dev = inter_pre_signal - inter_pre_mean;
    let inter_len = inter_activations.len();
    debug_assert_eq!(inter_means.len(), inter_len);
    for edge in inter_edges {
        let Some(idx) = inter_index(edge.post_neuron_id, inter_len) else {
            continue;
        };
        let post_activation = inter_activations[idx];
        let post_mean = inter_means[idx];
        edge.pending_coactivation = pre_dev * (post_activation - post_mean);
    }

    let action_pre_dev = action_pre_signal - inter_pre_mean;
    for edge in action_edges {
        let Some(idx) = action_array_index(edge.post_neuron_id) else {
            continue;
        };
        edge.pending_coactivation = action_pre_dev * (action_activations[idx] - action_means[idx]);
    }
}

fn apply_edge_weight_update_and_fold_pending(
    edges: &mut [SynapseEdge],
    params: &PlasticityStepParams,
) {
    for edge in edges {
        let uncapped_delta = params.eta * edge.eligibility - PLASTIC_WEIGHT_DECAY * edge.weight;
        let capped_delta = uncapped_delta.clamp(
            -params.max_weight_delta_per_tick,
            params.max_weight_delta_per_tick,
        );
        let updated_weight = edge.weight + capped_delta;
        edge.weight = constrain_weight(updated_weight);
        edge.eligibility =
            params.eligibility_retention * edge.eligibility + edge.pending_coactivation;
        edge.pending_coactivation = 0.0;
    }
}

fn prune_low_weight_synapses(brain: &mut BrainState, threshold: f32) {
    let mut pruned_any = false;

    let mut prune_group = |edges: &mut Vec<SynapseEdge>| {
        let before = edges.len();
        edges.retain(|synapse| {
            synapse.weight.abs() >= threshold
                || synapse.eligibility.abs() >= (PRUNE_ELIGIBILITY_MULTIPLIER * threshold)
        });
        pruned_any |= edges.len() != before;
    };
    for sensory in &mut brain.sensory {
        prune_group(&mut sensory.synapses);
    }
    for inter in &mut brain.inter {
        prune_group(&mut inter.synapses);
    }

    if pruned_any {
        refresh_action_synapse_starts_and_count(brain);
    }
}
