use super::*;
use crate::genome::constrain_weight;

const PLASTIC_WEIGHT_DECAY: f32 = 0.001;
const SYNAPSE_PRUNE_INTERVAL_TICKS: u64 = 10;
const PRUNE_ELIGIBILITY_MULTIPLIER: f32 = 2.0;
const ACTIVATION_MEAN_ALPHA: f32 = 0.05;

struct Tuning<'a> {
    eta: f32,
    eligibility_retention: f32,
    max_weight_delta_per_tick: f32,
    inter_deviations: &'a [f32],
    action_deviations: [f32; ACTION_COUNT],
}

pub(super) fn learn(
    brain: &mut BrainState,
    genes: &PlasticityGenes,
    age_turns: u64,
    learning: &LearningSettings,
    scratch: &mut BrainScratch,
) {
    #[cfg(feature = "profiling")]
    let stage_started = Instant::now();
    bootstrap_means(brain);
    let eta = learning.effective_eta(genes.hebb_eta_gain, age_turns);
    #[cfg(feature = "profiling")]
    profiling::record_brain_stage(BrainStage::PlasticitySetup, stage_started.elapsed());
    if eta > 0.0 {
        tune_synapses(brain, genes, eta, learning, scratch);
        if learning.synapse_prune_threshold > 0.0
            && should_prune_synapses(age_turns, learning.age_of_maturity)
        {
            #[cfg(feature = "profiling")]
            let stage_started = Instant::now();
            prune_low_weight_synapses(brain, learning.synapse_prune_threshold);
            #[cfg(feature = "profiling")]
            profiling::record_brain_stage(BrainStage::PlasticityPrune, stage_started.elapsed());
        }
    }
    update_activation_means(brain);
}

fn tune_synapses(
    brain: &mut BrainState,
    genes: &PlasticityGenes,
    eta: f32,
    learning: &LearningSettings,
    scratch: &mut BrainScratch,
) {
    debug_assert_eq!(brain.sensory_mean_activation.len(), brain.sensory.len());
    debug_assert_eq!(brain.inter_mean_activation.len(), brain.inter.len());
    debug_assert_eq!(brain.action_mean_activation.len(), brain.action.len());
    debug_assert_eq!(scratch.prev_inter.len(), brain.inter.len());
    let BrainScratch {
        inter_deviations,
        prev_inter,
        ..
    } = scratch;
    let inter_means = &brain.inter_mean_activation;
    let inter_activity = brain.inter.iter().map(|inter| inter.neuron.activation);
    inter_deviations.clear();
    inter_deviations.extend(
        inter_activity
            .zip(inter_means)
            .map(|(now, mean)| now - mean),
    );
    let mut action_deviations = [0.0; ACTION_COUNT];
    for ((deviation, action), mean) in action_deviations
        .iter_mut()
        .zip(&brain.action)
        .zip(&brain.action_mean_activation)
    {
        *deviation = action.activation - mean;
    }
    let tuning = Tuning {
        eta,
        eligibility_retention: genes.eligibility_retention,
        max_weight_delta_per_tick: learning.max_weight_delta_per_tick,
        inter_deviations,
        action_deviations,
    };

    #[cfg(feature = "profiling")]
    let stage_started = Instant::now();
    for (sensory, mean) in brain.sensory.iter_mut().zip(&brain.sensory_mean_activation) {
        let deviation = sensory.neuron.activation - mean;
        let (to_inter, to_action) = sensory.synapses.split_at_mut(sensory.action_synapse_start);
        tuning.tune_inter(to_inter, deviation);
        tuning.tune_action(to_action, deviation);
    }
    #[cfg(feature = "profiling")]
    profiling::record_brain_stage(BrainStage::PlasticitySensoryTuning, stage_started.elapsed());

    #[cfg(feature = "profiling")]
    let stage_started = Instant::now();
    for ((inter, mean), before) in brain.inter.iter_mut().zip(inter_means).zip(prev_inter) {
        let (to_inter, to_action) = inter.synapses.split_at_mut(inter.action_synapse_start);
        tuning.tune_inter(to_inter, *before - mean);
        tuning.tune_action(to_action, inter.neuron.activation - mean);
    }
    #[cfg(feature = "profiling")]
    profiling::record_brain_stage(BrainStage::PlasticityInterTuning, stage_started.elapsed());
}

impl Tuning<'_> {
    fn tune_inter(&self, edges: &mut [SynapseEdge], deviation: f32) {
        for edge in edges {
            if let Some(post) = edge.post_neuron_id.inter_index(self.inter_deviations.len()) {
                self.tune(edge, deviation * self.inter_deviations[post]);
            }
        }
    }

    fn tune_action(&self, edges: &mut [SynapseEdge], deviation: f32) {
        for edge in edges {
            if let Some(post) = edge.post_neuron_id.action_index() {
                self.tune(edge, deviation * self.action_deviations[post]);
            }
        }
    }

    #[inline(always)]
    fn tune(&self, edge: &mut SynapseEdge, coactivation: f32) {
        let limit = self.max_weight_delta_per_tick;
        let delta = self.eta * edge.eligibility - PLASTIC_WEIGHT_DECAY * edge.weight;
        edge.weight = constrain_weight(edge.weight + delta.clamp(-limit, limit));
        edge.eligibility = self.eligibility_retention * edge.eligibility + coactivation;
    }
}

fn activity(brain: &mut BrainState) -> impl Iterator<Item = (&mut f32, f32)> {
    let sensory = brain
        .sensory
        .iter()
        .map(|sensory| sensory.neuron.activation);
    let inter = brain.inter.iter().map(|inter| inter.neuron.activation);
    let action = brain.action.iter().map(|action| action.activation);
    let sensory = brain.sensory_mean_activation.iter_mut().zip(sensory);
    let inter = brain.inter_mean_activation.iter_mut().zip(inter);
    sensory
        .chain(inter)
        .chain(brain.action_mean_activation.iter_mut().zip(action))
}

fn bootstrap_means(brain: &mut BrainState) {
    if brain.means_initialized {
        return;
    }
    activity(brain).for_each(|(mean, now)| *mean = now);
    brain.means_initialized = true;
}

fn update_activation_means(brain: &mut BrainState) {
    let retention = 1.0 - ACTIVATION_MEAN_ALPHA;
    activity(brain).for_each(|(mean, now)| *mean = retention * *mean + ACTIVATION_MEAN_ALPHA * now);
}

fn should_prune_synapses(age_turns: u64, age_of_maturity: u32) -> bool {
    let maturity_ticks = u64::from(age_of_maturity);
    age_turns >= maturity_ticks && age_turns.is_multiple_of(SYNAPSE_PRUNE_INTERVAL_TICKS)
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
