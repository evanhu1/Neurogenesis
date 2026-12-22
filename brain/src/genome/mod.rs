use crate::topology::{
    action_neuron_id, constrain_weight, inter_index, inter_neuron_id, is_action_id, is_inter_id,
    is_sensory_id, ACTION_COUNT, ACTION_COUNT_U32, ACTION_ID_BASE, INTER_ID_BASE, SENSORY_COUNT,
};

const MAX_INTER_NEURONS: u32 = ACTION_ID_BASE - INTER_ID_BASE;
use rand::Rng;
use rand_distr::{Distribution, StandardNormal};
use std::cmp::Ordering;
use std::f32::consts::LN_10;
use types::{
    BrainTopology, LifecycleGenes, MutationRateGenes, NeuronId, OrganismGenome, PlasticityGenes,
    SeedGenomeConfig, SynapseGene, TopologyGenes,
};

mod mutation_rates;
mod sanitization;
mod scalar;
mod seed;
mod synapse_creation;
mod topology;

use mutation_rates::{
    effective_mutation_rate, effective_mutation_rates, mutate_mutation_rate_genes,
};
use sanitization::reconcile_synapse_count;
pub use sanitization::{align_genome_vectors, valid_genome, valid_seed_rates, valid_traits};
pub(crate) use scalar::inter_alpha_from_log_time_constant;
use scalar::{
    mutate_action_biases, mutate_inter_biases, mutate_inter_update_rates, mutate_synapse_weights,
};
pub use seed::generate_seed_genome;
pub(crate) use topology::{
    mutate_add_neuron_split_edge, mutate_add_synapse, mutate_remove_neuron, mutate_remove_synapse,
};

pub const MIN_MUTATED_VISION_DISTANCE: u32 = 1;
pub const MAX_MUTATED_VISION_DISTANCE: u32 = 10;
const MIN_MUTATED_AGE_OF_MATURITY: u32 = 0;
const MAX_MUTATED_AGE_OF_MATURITY: u32 = 10_000;
const MIN_MUTATED_MAX_ORGANISM_AGE: u32 = 1;
const MAX_MUTATED_MAX_ORGANISM_AGE: u32 = 100_000;
const MIN_MUTATED_MAX_WEIGHT_DELTA_PER_TICK: f32 = 0.005;
const MAX_MUTATED_MAX_WEIGHT_DELTA_PER_TICK: f32 = 0.5;
const LARGE_UNBOUNDED_LOG_STDDEV: f32 = 0.1;
pub(crate) const SYNAPSE_STRENGTH_MAX: f32 = 1.5;
pub(crate) const SYNAPSE_STRENGTH_MIN: f32 = 0.001;
const BIAS_MAX: f32 = 1.0;
const ELIGIBILITY_RETENTION_MIN: f32 = 0.0;
const ELIGIBILITY_RETENTION_MAX: f32 = 1.0;
const HEBB_ETA_GAIN_MIN: f32 = 0.0;
const HEBB_ETA_GAIN_MAX: f32 = 0.2;
const JUVENILE_ETA_SCALE_MIN: f32 = 0.0;
const JUVENILE_ETA_SCALE_MAX: f32 = 4.0;
const SYNAPSE_PRUNE_THRESHOLD_MIN: f32 = 0.0;
const SYNAPSE_PRUNE_THRESHOLD_MAX: f32 = 1.0;

const BIAS_PERTURBATION_STDDEV: f32 = 0.15;
const INTER_LOG_TIME_CONSTANT_PERTURBATION_STDDEV: f32 = 0.05;
const HEBB_ETA_GAIN_PERTURBATION_STDDEV: f32 = 0.005;
const JUVENILE_ETA_SCALE_PERTURBATION_STDDEV: f32 = 0.25;
const ELIGIBILITY_RETENTION_PERTURBATION_STDDEV: f32 = 0.05;
const SYNAPSE_PRUNE_THRESHOLD_PERTURBATION_STDDEV: f32 = 0.02;
const INTER_BIAS_PERTURB_NEURON_RATE: f32 = 0.8;
const INTER_UPDATE_RATE_PERTURB_NEURON_RATE: f32 = 0.8;
const SYNAPSE_WEIGHT_PERTURBATION_STDDEV: f32 = 0.15;
const SYNAPSE_WEIGHT_PERTURB_EDGE_RATE: f32 = 0.8;
const SYNAPSE_WEIGHT_REPLACEMENT_RATE: f32 = 0.1;
const BODY_COLOR_PERTURBATION_STDDEV: f32 = 0.12;
const BODY_COLOR_MUTATION_RATE: f32 = 0.1;
pub(crate) const INTER_TIME_CONSTANT_MIN: f32 = 0.1;
pub(crate) const INTER_TIME_CONSTANT_MAX: f32 = 10.0;
pub(crate) const INTER_LOG_TIME_CONSTANT_MIN: f32 = -LN_10;
pub(crate) const INTER_LOG_TIME_CONSTANT_MAX: f32 = LN_10;
pub(crate) const DEFAULT_INTER_LOG_TIME_CONSTANT: f32 = -1.203_972_8;
const NEW_NEURON_PERTURBATION_SCALE: f32 = 0.5;
const SYNAPSE_WEIGHT_LOG_NORMAL_MU: f32 = -0.5;
const SYNAPSE_WEIGHT_LOG_NORMAL_SIGMA: f32 = 0.8;
const INITIAL_SYNAPSE_EXCITATORY_PROBABILITY: f32 = 0.8;

pub fn mutate_genome<R: Rng + ?Sized>(
    genome: &mut OrganismGenome,
    seed_genome_config: &SeedGenomeConfig,
    global_mutation_rate_modifier: f32,
    meta_mutation_enabled: bool,
    rng: &mut R,
) {
    debug_assert!(valid_genome(genome));
    let inherited_rates = effective_mutation_rates(genome, global_mutation_rate_modifier);

    if rng.random::<f32>() < inherited_rates.age_of_maturity {
        genome.lifecycle.age_of_maturity = perturb_multiplicative_u32(
            genome.lifecycle.age_of_maturity,
            LARGE_UNBOUNDED_LOG_STDDEV,
            MIN_MUTATED_AGE_OF_MATURITY,
            MAX_MUTATED_AGE_OF_MATURITY,
            rng,
        );
    }
    if rng.random::<f32>() < inherited_rates.body_mass {
        genome.lifecycle.body_mass = perturb_multiplicative_u32(
            genome.lifecycle.body_mass,
            LARGE_UNBOUNDED_LOG_STDDEV,
            types::MIN_BODY_MASS,
            types::MAX_BODY_MASS,
            rng,
        );
    }
    if rng.random::<f32>() < inherited_rates.max_organism_age {
        genome.lifecycle.max_organism_age = perturb_multiplicative_u32(
            genome.lifecycle.max_organism_age,
            LARGE_UNBOUNDED_LOG_STDDEV,
            MIN_MUTATED_MAX_ORGANISM_AGE,
            MAX_MUTATED_MAX_ORGANISM_AGE,
            rng,
        );
    }
    if rng.random::<f32>() < inherited_rates.recurrent_inputs {
        genome.topology.recurrent_inputs = !genome.topology.recurrent_inputs;
    }
    if rng.random::<f32>() < inherited_rates.vision_distance {
        genome.topology.vision_distance = step_u32(
            genome.topology.vision_distance,
            MIN_MUTATED_VISION_DISTANCE,
            MAX_MUTATED_VISION_DISTANCE,
            rng,
        );
    }
    if rng.random::<f32>() < inherited_rates.hebb_eta_gain {
        genome.plasticity.hebb_eta_gain = perturb_clamped(
            genome.plasticity.hebb_eta_gain,
            HEBB_ETA_GAIN_PERTURBATION_STDDEV,
            HEBB_ETA_GAIN_MIN,
            HEBB_ETA_GAIN_MAX,
            rng,
        );
    }
    if rng.random::<f32>() < inherited_rates.juvenile_eta_scale {
        genome.plasticity.juvenile_eta_scale = perturb_clamped(
            genome.plasticity.juvenile_eta_scale,
            JUVENILE_ETA_SCALE_PERTURBATION_STDDEV,
            JUVENILE_ETA_SCALE_MIN,
            JUVENILE_ETA_SCALE_MAX,
            rng,
        );
    }
    if rng.random::<f32>()
        < effective_mutation_rate(BODY_COLOR_MUTATION_RATE, global_mutation_rate_modifier)
    {
        genome.lifecycle.body_color = mutate_body_color(genome.lifecycle.body_color, rng);
    }
    if rng.random::<f32>() < inherited_rates.inter_bias {
        mutate_inter_biases(genome, rng);
    }
    if rng.random::<f32>() < inherited_rates.inter_bias {
        mutate_action_biases(genome, rng);
    }
    if rng.random::<f32>() < inherited_rates.inter_update_rate {
        mutate_inter_update_rates(genome, rng);
    }
    if rng.random::<f32>() < inherited_rates.eligibility_retention {
        genome.plasticity.eligibility_retention = perturb_clamped(
            genome.plasticity.eligibility_retention,
            ELIGIBILITY_RETENTION_PERTURBATION_STDDEV,
            ELIGIBILITY_RETENTION_MIN,
            ELIGIBILITY_RETENTION_MAX,
            rng,
        );
    }
    if rng.random::<f32>() < inherited_rates.synapse_prune_threshold {
        genome.plasticity.synapse_prune_threshold = perturb_clamped(
            genome.plasticity.synapse_prune_threshold,
            SYNAPSE_PRUNE_THRESHOLD_PERTURBATION_STDDEV,
            SYNAPSE_PRUNE_THRESHOLD_MIN,
            SYNAPSE_PRUNE_THRESHOLD_MAX,
            rng,
        );
    }
    if rng.random::<f32>() < inherited_rates.synapse_weight_perturbation {
        mutate_synapse_weights(genome, rng);
    }
    if rng.random::<f32>() < inherited_rates.add_synapse {
        mutate_add_synapse(genome, rng);
    }
    if rng.random::<f32>() < inherited_rates.remove_synapse {
        mutate_remove_synapse(genome, rng);
    }
    if rng.random::<f32>() < inherited_rates.remove_neuron {
        mutate_remove_neuron(genome, rng);
    }
    if rng.random::<f32>() < inherited_rates.add_neuron_split_edge {
        mutate_add_neuron_split_edge(genome, rng);
    }
    if rng.random::<f32>() < inherited_rates.max_weight_delta_per_tick {
        genome.plasticity.max_weight_delta_per_tick = perturb_multiplicative_f32(
            genome.plasticity.max_weight_delta_per_tick,
            LARGE_UNBOUNDED_LOG_STDDEV,
            MIN_MUTATED_MAX_WEIGHT_DELTA_PER_TICK,
            MAX_MUTATED_MAX_WEIGHT_DELTA_PER_TICK,
            rng,
        );
    }

    reconcile_synapse_count(genome, rng);

    if meta_mutation_enabled {
        mutate_mutation_rate_genes(genome, seed_genome_config, rng);
    }
}

fn align_vec_to<T>(values: &mut Vec<T>, target_len: usize, mut fill: impl FnMut() -> T) {
    while values.len() < target_len {
        values.push(fill());
    }
    values.truncate(target_len);
}

fn mutate_many_or_one<T, R: Rng + ?Sized>(
    values: &mut [T],
    per_item_rate: f32,
    rng: &mut R,
    mut mutate_one: impl FnMut(&mut T, &mut R),
) {
    if values.is_empty() {
        return;
    }

    let len = values.len();
    let mut mutated_any = false;
    for value in values.iter_mut() {
        if rng.random::<f32>() >= per_item_rate {
            continue;
        }
        mutated_any = true;
        mutate_one(value, rng);
    }

    if !mutated_any {
        let idx = rng.random_range(0..len);
        mutate_one(&mut values[idx], rng);
    }
}

fn step_u32<R: Rng + ?Sized>(value: u32, min: u32, max: u32, rng: &mut R) -> u32 {
    if min >= max {
        return min;
    }
    if value <= min {
        return min.saturating_add(1).min(max);
    }
    if value >= max {
        return max.saturating_sub(1).max(min);
    }
    if rng.random::<bool>() {
        value.saturating_add(1).min(max)
    } else {
        value.saturating_sub(1).max(min)
    }
}

fn perturb_multiplicative_u32<R: Rng + ?Sized>(
    value: u32,
    log_stddev: f32,
    min: u32,
    max: u32,
    rng: &mut R,
) -> u32 {
    if min >= max {
        return min;
    }
    let scale = (log_stddev * standard_normal(rng)).exp();
    let scaled = ((value as f32) * scale)
        .round()
        .clamp(min as f32, max as f32) as u32;
    if scaled != value {
        return scaled;
    }
    step_u32(value, min, max, rng)
}

fn perturb_multiplicative_f32<R: Rng + ?Sized>(
    value: f32,
    log_stddev: f32,
    min: f32,
    max: f32,
    rng: &mut R,
) -> f32 {
    let scale = (log_stddev * standard_normal(rng)).exp();
    (value * scale).clamp(min, max)
}

fn sample_initial_log_time_constant<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    perturb_clamped(
        DEFAULT_INTER_LOG_TIME_CONSTANT,
        0.5,
        INTER_LOG_TIME_CONSTANT_MIN,
        INTER_LOG_TIME_CONSTANT_MAX,
        rng,
    )
}

fn sample_body_color<R: Rng + ?Sized>(rng: &mut R) -> types::RgbColor {
    types::RgbColor {
        r: rng.random::<f32>(),
        g: rng.random::<f32>(),
        b: rng.random::<f32>(),
    }
    .clamped()
}

fn mutate_body_color<R: Rng + ?Sized>(color: types::RgbColor, rng: &mut R) -> types::RgbColor {
    types::RgbColor {
        r: color.r + BODY_COLOR_PERTURBATION_STDDEV * standard_normal(rng),
        g: color.g + BODY_COLOR_PERTURBATION_STDDEV * standard_normal(rng),
        b: color.b + BODY_COLOR_PERTURBATION_STDDEV * standard_normal(rng),
    }
    .clamped()
}

fn sample_initial_bias<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    perturb_clamped(
        0.0,
        BIAS_PERTURBATION_STDDEV * 2.0,
        -BIAS_MAX,
        BIAS_MAX,
        rng,
    )
}

fn perturb_clamped<R: Rng + ?Sized>(
    value: f32,
    stddev: f32,
    min: f32,
    max: f32,
    rng: &mut R,
) -> f32 {
    let normal = standard_normal(rng);
    (value + normal * stddev).clamp(min, max)
}

fn standard_normal<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    StandardNormal.sample(rng)
}

fn max_possible_synapses(num_neurons: u32) -> u32 {
    let pre_count = u64::from(SENSORY_COUNT + num_neurons);
    let post_count = u64::from(num_neurons + ACTION_COUNT_U32);
    let all_pairs = pre_count.saturating_mul(post_count);
    all_pairs.min(u64::from(u32::MAX)) as u32
}
