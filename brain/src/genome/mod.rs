use crate::topology::{constrain_weight, ACTION_COUNT_U32, ACTION_ID_BASE, INTER_ID_BASE};
use rand::Rng;
use rand_distr::{Distribution, StandardNormal};
use std::f32::consts::LN_10;
use types::{action_neuron_id, inter_neuron_id, MAX_INTER_NEURONS};
use types::{
    BrainTopology, EvolutionConfig, HiddenGene, LifecycleGenes, NeuronId, OrganismGenome,
    PlasticityGenes, SeedGenomeConfig, SensoryReceptor, SynapseGene, TopologyGenes, VisualReceptor,
};

mod receptors;
mod scalar;
mod seed;
mod synapse_creation;
mod topology;
mod validation;

use receptors::{mutate_add_receptor, mutate_receptor, mutate_remove_receptor};
pub(crate) use scalar::inter_alpha_from_log_time_constant;
use scalar::{
    mutate_action_biases, mutate_inter_biases, mutate_inter_update_rates, mutate_synapse_weight,
};
pub use seed::generate_seed_genome;
use synapse_creation::mutate_add_synapse;
use topology::{mutate_add_neuron_split_edge, mutate_remove_neuron, mutate_remove_synapse};
pub use validation::valid_genome;

const BODY_LOG_STDDEV: f32 = 0.1;
pub(crate) const SYNAPSE_STRENGTH_MAX: f32 = 1.5;
pub(crate) const SYNAPSE_STRENGTH_MIN: f32 = 0.001;
const BIAS_MAX: f32 = 1.0;
const ELIGIBILITY_RETENTION_MIN: f32 = 0.0;
const ELIGIBILITY_RETENTION_MAX: f32 = 1.0;
const HEBB_ETA_GAIN_MIN: f32 = 0.0;
const HEBB_ETA_GAIN_MAX: f32 = 0.2;

const BIAS_PERTURBATION_STDDEV: f32 = 0.15;
const INTER_LOG_TIME_CONSTANT_PERTURBATION_STDDEV: f32 = 0.05;
const HEBB_ETA_GAIN_PERTURBATION_STDDEV: f32 = 0.005;
const ELIGIBILITY_RETENTION_PERTURBATION_STDDEV: f32 = 0.05;
const SYNAPSE_WEIGHT_PERTURBATION_STDDEV: f32 = 0.15;
const SYNAPSE_WEIGHT_REPLACEMENT_RATE: f32 = 0.1;
const BODY_COLOR_PERTURBATION_STDDEV: f32 = 0.12;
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
    rates: &EvolutionConfig,
    rng: &mut R,
) {
    if rates.global_mutation_rate_modifier == 0.0 {
        return;
    }
    debug_assert!(valid_genome(genome));
    let body_rate = rates.effective_rate(rates.mutation_rate_body);
    let neuron_rate = rates.effective_rate(rates.mutation_rate_neuron);

    if rng.random::<f32>() < body_rate {
        genome.lifecycle.body_mass = perturb_multiplicative_u32(
            genome.lifecycle.body_mass,
            BODY_LOG_STDDEV,
            types::MIN_BODY_MASS,
            types::MAX_BODY_MASS,
            rng,
        );
    }
    if rng.random::<f32>() < body_rate {
        genome.lifecycle.max_organism_age = perturb_multiplicative_u32(
            genome.lifecycle.max_organism_age,
            BODY_LOG_STDDEV,
            1,
            types::MAX_MUTATED_LIFESPAN,
            rng,
        );
    }
    if rng.random::<f32>() < rates.effective_rate(rates.mutation_rate_recurrent_inputs) {
        genome.topology.recurrent_inputs = !genome.topology.recurrent_inputs;
    }
    if rng.random::<f32>() < body_rate {
        genome.topology.vision_distance = step_u32(
            genome.topology.vision_distance,
            types::MIN_VISION_DISTANCE,
            types::MAX_VISION_DISTANCE,
            rng,
        );
    }
    if rng.random::<f32>() < rates.effective_rate(rates.mutation_rate_hebb_eta_gain) {
        genome.plasticity.hebb_eta_gain = perturb_clamped(
            genome.plasticity.hebb_eta_gain,
            HEBB_ETA_GAIN_PERTURBATION_STDDEV,
            HEBB_ETA_GAIN_MIN,
            HEBB_ETA_GAIN_MAX,
            rng,
        );
    }
    if rng.random::<f32>() < body_rate {
        genome.lifecycle.body_color = mutate_body_color(genome.lifecycle.body_color, rng);
    }
    if rng.random::<f32>() < neuron_rate {
        mutate_inter_biases(genome, rng);
    }
    if rng.random::<f32>() < neuron_rate {
        mutate_action_biases(genome, rng);
    }
    if rng.random::<f32>() < neuron_rate {
        mutate_inter_update_rates(genome, rng);
    }
    if rng.random::<f32>() < rates.effective_rate(rates.mutation_rate_eligibility_retention) {
        genome.plasticity.eligibility_retention = perturb_clamped(
            genome.plasticity.eligibility_retention,
            ELIGIBILITY_RETENTION_PERTURBATION_STDDEV,
            ELIGIBILITY_RETENTION_MIN,
            ELIGIBILITY_RETENTION_MAX,
            rng,
        );
    }
    if rng.random::<f32>() < rates.effective_rate(rates.mutation_rate_weight) {
        mutate_synapse_weight(genome, rng);
    }
    if rng.random::<f32>() < rates.effective_rate(rates.mutation_rate_add_synapse) {
        mutate_add_synapse(genome, rng);
    }
    if rng.random::<f32>() < rates.effective_rate(rates.mutation_rate_remove_synapse) {
        mutate_remove_synapse(genome, rng);
    }
    if rng.random::<f32>() < rates.effective_rate(rates.mutation_rate_remove_neuron) {
        mutate_remove_neuron(genome, rng);
    }
    if rng.random::<f32>() < rates.effective_rate(rates.mutation_rate_add_neuron_split_edge) {
        mutate_add_neuron_split_edge(genome, rng);
    }
    if rng.random::<f32>() < rates.effective_rate(rates.mutation_rate_receptor) {
        mutate_receptor(genome, rng);
    }
    if rng.random::<f32>() < rates.effective_rate(rates.mutation_rate_add_receptor) {
        mutate_add_receptor(genome, rng);
    }
    if rng.random::<f32>() < rates.effective_rate(rates.mutation_rate_remove_receptor) {
        mutate_remove_receptor(genome, rng);
    }
    debug_assert!(valid_genome(genome));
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
