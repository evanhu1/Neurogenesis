use crate::genome::*;
use crate::parts::*;
use kernel::RgbColor;
use rand::Rng;
use serde::{Deserialize, Serialize};

mod receptors;
mod scalar;
mod topology;

use receptors::{mutate_add_receptor, mutate_receptor, mutate_remove_receptor};
use scalar::{
    mutate_action_biases, mutate_inter_biases, mutate_inter_update_rates, mutate_synapse_weight,
};
use topology::{mutate_add_neuron_split_edge, mutate_remove_neuron, mutate_remove_synapse};

const MAX_MUTATED_LIFESPAN: u32 = 100_000;
const BODY_LOG_STDDEV: f32 = 0.1;
const INTER_LOG_TIME_CONSTANT_PERTURBATION_STDDEV: f32 = 0.05;
const HEBB_ETA_GAIN_PERTURBATION_STDDEV: f32 = 0.005;
const ELIGIBILITY_RETENTION_PERTURBATION_STDDEV: f32 = 0.05;
const SYNAPSE_WEIGHT_PERTURBATION_STDDEV: f32 = 0.15;
const SYNAPSE_WEIGHT_REPLACEMENT_RATE: f32 = 0.1;
const BODY_COLOR_PERTURBATION_STDDEV: f32 = 0.12;
const NEW_NEURON_PERTURBATION_SCALE: f32 = 0.5;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct MutationRates {
    pub global_mutation_rate_modifier: f32,
    pub mutation_rate_weight: f32,
    pub mutation_rate_neuron: f32,
    pub mutation_rate_body: f32,
    pub mutation_rate_recurrent_inputs: f32,
    pub mutation_rate_hebb_eta_gain: f32,
    pub mutation_rate_eligibility_retention: f32,
    pub mutation_rate_add_synapse: f32,
    pub mutation_rate_remove_synapse: f32,
    pub mutation_rate_add_neuron_split_edge: f32,
    pub mutation_rate_remove_neuron: f32,
    pub mutation_rate_receptor: f32,
    pub mutation_rate_add_receptor: f32,
    pub mutation_rate_remove_receptor: f32,
}

impl Default for MutationRates {
    fn default() -> Self {
        Self {
            global_mutation_rate_modifier: 1.0,
            mutation_rate_weight: 0.5,
            mutation_rate_neuron: 0.1,
            mutation_rate_body: 0.1,
            mutation_rate_recurrent_inputs: 0.01,
            mutation_rate_hebb_eta_gain: 0.05,
            mutation_rate_eligibility_retention: 0.1,
            mutation_rate_add_synapse: 0.1,
            mutation_rate_remove_synapse: 0.1,
            mutation_rate_add_neuron_split_edge: 0.1,
            mutation_rate_remove_neuron: 0.05,
            mutation_rate_receptor: 0.1,
            mutation_rate_add_receptor: 0.05,
            mutation_rate_remove_receptor: 0.05,
        }
    }
}

impl MutationRates {
    pub fn effective_rate(&self, probability: f32) -> f32 {
        (probability * self.global_mutation_rate_modifier).min(0.5)
    }
}

impl Constants for MutationRates {
    fn validate(&self) -> Result<(), String> {
        if !self.global_mutation_rate_modifier.is_finite()
            || self.global_mutation_rate_modifier < 0.0
        {
            return Err("global_mutation_rate_modifier must be finite and >= 0".into());
        }
        for (name, value) in [
            ("weight", self.mutation_rate_weight),
            ("neuron", self.mutation_rate_neuron),
            ("body", self.mutation_rate_body),
            ("recurrent_inputs", self.mutation_rate_recurrent_inputs),
            ("hebb_eta_gain", self.mutation_rate_hebb_eta_gain),
            (
                "eligibility_retention",
                self.mutation_rate_eligibility_retention,
            ),
            ("add_synapse", self.mutation_rate_add_synapse),
            ("remove_synapse", self.mutation_rate_remove_synapse),
            (
                "add_neuron_split_edge",
                self.mutation_rate_add_neuron_split_edge,
            ),
            ("remove_neuron", self.mutation_rate_remove_neuron),
            ("receptor", self.mutation_rate_receptor),
            ("add_receptor", self.mutation_rate_add_receptor),
            ("remove_receptor", self.mutation_rate_remove_receptor),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return Err(format!("mutation_rate_{name} must be in [0, 1]"));
            }
        }
        Ok(())
    }
}

impl Mutation for MutationRates {
    fn mutate(&self, genome: &mut OrganismGenome, rng: &mut impl Rng) {
        let rates = self;
        if rates.global_mutation_rate_modifier == 0.0 {
            return;
        }
        debug_assert!(genome.valid());
        let body_rate = rates.effective_rate(rates.mutation_rate_body);
        let neuron_rate = rates.effective_rate(rates.mutation_rate_neuron);

        if rng.random::<f32>() < body_rate {
            genome.lifecycle.body_mass = perturb_multiplicative_u32(
                genome.lifecycle.body_mass,
                BODY_LOG_STDDEV,
                MIN_BODY_MASS,
                MAX_BODY_MASS,
                rng,
            );
        }
        if rng.random::<f32>() < body_rate {
            genome.lifecycle.max_organism_age = perturb_multiplicative_u32(
                genome.lifecycle.max_organism_age,
                BODY_LOG_STDDEV,
                1,
                MAX_MUTATED_LIFESPAN,
                rng,
            );
        }
        if rng.random::<f32>() < rates.effective_rate(rates.mutation_rate_recurrent_inputs) {
            genome.topology.recurrent_inputs = !genome.topology.recurrent_inputs;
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
            add_synapse(genome, rng);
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
        debug_assert!(genome.valid());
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

fn mutate_body_color<R: Rng + ?Sized>(color: RgbColor, rng: &mut R) -> RgbColor {
    RgbColor {
        r: color.r + BODY_COLOR_PERTURBATION_STDDEV * standard_normal(rng),
        g: color.g + BODY_COLOR_PERTURBATION_STDDEV * standard_normal(rng),
        b: color.b + BODY_COLOR_PERTURBATION_STDDEV * standard_normal(rng),
    }
    .clamped()
}
