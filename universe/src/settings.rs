use crate::{brain::genome::valid_genome, OrganismGenome};
use serde::{Deserialize, Serialize};

pub const MIN_BODY_MASS: u32 = 100;
pub const MAX_BODY_MASS: u32 = 1100;
pub const MAX_MUTATED_LIFESPAN: u32 = 100_000;
const MIN_VISION_DISTANCE: u32 = 1;
const MAX_VISION_DISTANCE: u32 = 10;

pub(crate) const FERTILITY_SEED_MIX: u64 = 0x6A09_E667_F3BC_C909;
pub(crate) const FERTILITY_JITTER_SEED_MIX: u64 = 0x510E_527F_9B05_688C;
pub(crate) const FERTILITY_NOISE_SCALE: f32 = 0.012;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Settings {
    pub world_width: u32,
    pub interaction_fov_deg: f32,
    pub vision_distance: u32,
    pub num_organisms: u32,
    pub food_energy: f32,
    pub passive_metabolism_cost_per_unit: f32,
    pub body_mass_metabolic_cost_coeff: f32,
    pub motor_energy_cost: f32,
    pub food_regrowth_interval: u32,
    pub food_regrowth_jitter: u32,
    pub food_fertility_threshold: f32,
    pub food_fertility_jitter_strength: f32,
    pub evolution: EvolutionConfig,
    pub learning: LearningConfig,
    pub runtime_plasticity_enabled: bool,
    pub force_random_actions: bool,
    pub consume_on_kill: bool,
    pub seed: SeedGenome,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            world_width: 40,
            interaction_fov_deg: 90.0,
            vision_distance: 5,
            num_organisms: 2000,
            food_energy: 80.0,
            passive_metabolism_cost_per_unit: 0.004,
            body_mass_metabolic_cost_coeff: 1.0,
            motor_energy_cost: 0.4,
            food_regrowth_interval: 200,
            food_regrowth_jitter: 50,
            food_fertility_threshold: 0.5,
            food_fertility_jitter_strength: 3.0,
            evolution: EvolutionConfig {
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
            },
            learning: LearningConfig {
                age_of_maturity: 50,
                juvenile_eta_scale: 2.0,
                max_weight_delta_per_tick: 0.05,
                synapse_prune_threshold: 0.05,
            },
            runtime_plasticity_enabled: true,
            force_random_actions: false,
            consume_on_kill: true,
            seed: SeedGenome {
                num_neurons: 0,
                num_synapses: 10,
                recurrent_inputs: false,
                body_mass: 300,
                max_organism_age: 1000,
                hebb_eta_gain: 0.02,
                eligibility_retention: 0.95,
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SeedGenome {
    pub num_neurons: u32,
    pub num_synapses: u32,
    pub recurrent_inputs: bool,
    pub body_mass: u32,
    pub max_organism_age: u32,
    pub hebb_eta_gain: f32,
    pub eligibility_retention: f32,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct EvolutionConfig {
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

impl EvolutionConfig {
    pub fn effective_rate(&self, probability: f32) -> f32 {
        (probability * self.global_mutation_rate_modifier).min(0.5)
    }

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

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LearningConfig {
    pub age_of_maturity: u32,
    pub juvenile_eta_scale: f32,
    pub max_weight_delta_per_tick: f32,
    pub synapse_prune_threshold: f32,
}

impl LearningConfig {
    pub fn effective_eta(&self, gain: f32, age: u64) -> f32 {
        if age < u64::from(self.age_of_maturity) {
            gain * self.juvenile_eta_scale
        } else {
            gain
        }
    }
}

impl Settings {
    pub fn interaction_half_angle_deg(&self) -> f32 {
        self.interaction_fov_deg * 0.5
    }

    pub(crate) fn interaction_cos_squared(&self) -> f32 {
        self.interaction_half_angle_deg().to_radians().cos().powi(2)
    }

    pub(crate) fn allows(&self, genome: &OrganismGenome) -> bool {
        valid_genome(genome)
            && (genome.plasticity.hebb_eta_gain * self.learning.juvenile_eta_scale).is_finite()
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        if !(self.interaction_fov_deg > 0.0 && self.interaction_fov_deg <= 180.0) {
            return Err("interaction_fov_deg must be positive and at most 180 degrees".into());
        }
        if !(MIN_VISION_DISTANCE..=MAX_VISION_DISTANCE).contains(&self.vision_distance) {
            return Err(format!(
                "vision_distance must be in [{MIN_VISION_DISTANCE}, {MAX_VISION_DISTANCE}]"
            ));
        }
        if self.num_organisms == 0 {
            return Err("num_organisms must be greater than zero".to_owned());
        }
        if !self.food_energy.is_finite() || self.food_energy <= 0.0 {
            return Err("food_energy must be greater than zero".to_owned());
        }
        if !self.passive_metabolism_cost_per_unit.is_finite()
            || self.passive_metabolism_cost_per_unit < 0.0
        {
            return Err("passive_metabolism_cost_per_unit must be finite and >= 0".to_owned());
        }
        if !self.body_mass_metabolic_cost_coeff.is_finite()
            || self.body_mass_metabolic_cost_coeff < 0.0
        {
            return Err("body_mass_metabolic_cost_coeff must be finite and >= 0".to_owned());
        }
        if !self.motor_energy_cost.is_finite() || self.motor_energy_cost < 0.0 {
            return Err("motor_energy_cost must be >= 0".to_owned());
        }
        if self.food_regrowth_interval == 0 {
            return Err("food_regrowth_interval must be greater than zero".to_owned());
        }
        if !(0.0..=1.0).contains(&self.food_fertility_threshold) {
            return Err("food_fertility_threshold must be in [0.0, 1.0]".to_owned());
        }
        if !self.food_fertility_jitter_strength.is_finite()
            || self.food_fertility_jitter_strength < 1.0
        {
            return Err("food_fertility_jitter_strength must be finite and >= 1".to_owned());
        }
        self.evolution.validate()?;
        let learning = &self.learning;
        for (name, value) in [
            ("juvenile_eta_scale", learning.juvenile_eta_scale),
            (
                "max_weight_delta_per_tick",
                learning.max_weight_delta_per_tick,
            ),
            ("synapse_prune_threshold", learning.synapse_prune_threshold),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(format!("learning.{name} must be finite and >= 0"));
            }
        }
        let seed = &self.seed;
        if !seed.hebb_eta_gain.is_finite()
            || seed.hebb_eta_gain < 0.0
            || !(seed.hebb_eta_gain * learning.juvenile_eta_scale).is_finite()
        {
            return Err("seed learning rates must be finite and >= 0".into());
        }
        if !(0.0..=1.0).contains(&seed.eligibility_retention) {
            return Err("seed.eligibility_retention must be in [0, 1]".into());
        }
        if seed.max_organism_age == 0 {
            return Err("seed.max_organism_age must be positive".into());
        }
        if !(MIN_BODY_MASS..=MAX_BODY_MASS).contains(&seed.body_mass) {
            return Err(format!(
                "seed.body_mass must be in [{MIN_BODY_MASS}, {MAX_BODY_MASS}]"
            ));
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn test_fixture() -> Self {
        Self {
            world_width: 10,
            interaction_fov_deg: 90.0,
            vision_distance: 2,
            num_organisms: 10,
            food_energy: 10.0,
            passive_metabolism_cost_per_unit: 0.005,
            body_mass_metabolic_cost_coeff: 1.0,
            motor_energy_cost: 1.0,
            food_regrowth_interval: 10,
            food_regrowth_jitter: 2,
            food_fertility_threshold: 0.6,
            food_fertility_jitter_strength: 1.0,
            evolution: EvolutionConfig {
                global_mutation_rate_modifier: 1.0,
                ..EvolutionConfig::default()
            },
            learning: LearningConfig {
                age_of_maturity: 0,
                juvenile_eta_scale: 0.5,
                max_weight_delta_per_tick: 0.05,
                synapse_prune_threshold: 0.01,
            },
            runtime_plasticity_enabled: true,
            force_random_actions: false,
            consume_on_kill: false,
            seed: SeedGenome {
                num_neurons: 1,
                num_synapses: 0,
                recurrent_inputs: false,
                body_mass: 300,
                max_organism_age: 500,
                hebb_eta_gain: 0.0,
                eligibility_retention: 0.9,
            },
        }
    }
}
