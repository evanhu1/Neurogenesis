mod evaluation;
mod expression;
mod plasticity;
mod topology;

#[cfg(test)]
pub use expression::{make_action_neuron, make_sensory_neuron};
pub use topology::{ACTION_COUNT, ACTION_COUNT_U32};

use crate::genome::{OrganismGenome, PlasticityGenes};
use crate::parts::{self, *};
#[cfg(feature = "profiling")]
use crate::profiling::{self, BrainStage};
use serde::{Deserialize, Serialize};
#[cfg(feature = "profiling")]
use std::time::Instant;
use topology::refresh_action_synapse_starts_and_count;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LearningSettings {
    pub runtime_plasticity_enabled: bool,
    pub age_of_maturity: u32,
    pub juvenile_eta_scale: f32,
    pub max_weight_delta_per_tick: f32,
    pub synapse_prune_threshold: f32,
}

impl Default for LearningSettings {
    fn default() -> Self {
        Self {
            runtime_plasticity_enabled: true,
            age_of_maturity: 50,
            juvenile_eta_scale: 2.0,
            max_weight_delta_per_tick: 0.05,
            synapse_prune_threshold: 0.05,
        }
    }
}

impl LearningSettings {
    fn effective_eta(&self, gain: f32, age: u64) -> f32 {
        if age < u64::from(self.age_of_maturity) {
            gain * self.juvenile_eta_scale
        } else {
            gain
        }
    }
}

impl Constants for LearningSettings {
    fn validate(&self) -> Result<(), String> {
        for (name, value) in [
            ("juvenile_eta_scale", self.juvenile_eta_scale),
            ("max_weight_delta_per_tick", self.max_weight_delta_per_tick),
            ("synapse_prune_threshold", self.synapse_prune_threshold),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(format!("brain.{name} must be finite and >= 0"));
            }
        }
        Ok(())
    }
}

impl parts::Brain for BrainState {
    type Settings = LearningSettings;
    type Scratch = BrainScratch;

    fn grow(genome: &OrganismGenome) -> Self {
        expression::grow(genome)
    }

    fn think(&mut self, senses: &Senses, scratch: &mut BrainScratch) -> Drives {
        evaluation::evaluate(self, senses, scratch)
    }

    fn learn(
        &mut self,
        genome: &OrganismGenome,
        age: u64,
        settings: &LearningSettings,
        scratch: &mut BrainScratch,
    ) {
        if !settings.runtime_plasticity_enabled {
            return;
        }
        let genes = &genome.plasticity;
        let eta = settings.effective_eta(genes.hebb_eta_gain, age);
        plasticity::compute_pending_coactivations(self, eta, scratch);
        plasticity::apply_runtime_weight_updates(self, genes, age, settings);
    }

    fn upkeep(&self) -> f32 {
        self.inter.len() as f32 + self.sensory.len() as f32
    }

    fn valid(&self, genome: &OrganismGenome, settings: &LearningSettings) -> bool {
        let receptors = genome.topology.visual_receptors.len() as u32;
        let sighted = self.sensory.iter().all(|n| match n.receptor {
            SensoryReceptor::Vision { receptor, .. } => receptor < receptors,
            _ => true,
        });
        sighted
            && topology::valid_layout(self)
            && (genome.plasticity.hebb_eta_gain * settings.juvenile_eta_scale).is_finite()
    }

    fn network(&self) -> Option<&BrainState> {
        Some(self)
    }

    fn learning_rate(genome: &OrganismGenome, age: u64, settings: &LearningSettings) -> f32 {
        if settings.runtime_plasticity_enabled {
            settings.effective_eta(genome.plasticity.hebb_eta_gain, age)
        } else {
            0.0
        }
    }
}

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
