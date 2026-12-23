use crate::brain::ACTION_COUNT_U32;
use crate::parts::{self, *};
use rand::Rng;
use rand_distr::{Distribution, StandardNormal};
use serde::{Deserialize, Serialize};
use std::f32::consts::LN_10;

mod founder;
mod synapses;
mod validation;

pub(crate) use synapses::{add_synapse, sample_synapse_weight};

pub const MAX_RECEPTOR_FOCUS: f32 = 32.0;
pub const MIN_BODY_MASS: u32 = 100;
pub const MAX_BODY_MASS: u32 = 1100;

pub(crate) const SYNAPSE_STRENGTH_MAX: f32 = 1.5;
pub(crate) const SYNAPSE_STRENGTH_MIN: f32 = 0.001;
pub(crate) const BIAS_MAX: f32 = 1.0;
pub(crate) const ELIGIBILITY_RETENTION_MIN: f32 = 0.0;
pub(crate) const ELIGIBILITY_RETENTION_MAX: f32 = 1.0;
pub(crate) const HEBB_ETA_GAIN_MIN: f32 = 0.0;
pub(crate) const HEBB_ETA_GAIN_MAX: f32 = 0.2;

pub(crate) const BIAS_PERTURBATION_STDDEV: f32 = 0.15;
pub(crate) const INTER_TIME_CONSTANT_MIN: f32 = 0.1;
pub(crate) const INTER_TIME_CONSTANT_MAX: f32 = 10.0;
pub(crate) const INTER_LOG_TIME_CONSTANT_MIN: f32 = -LN_10;
pub(crate) const INTER_LOG_TIME_CONSTANT_MAX: f32 = LN_10;
pub(crate) const DEFAULT_INTER_LOG_TIME_CONSTANT: f32 = -1.203_972_8;

pub(crate) const SYNAPSE_WEIGHT_LOG_NORMAL_MU: f32 = -0.5;
pub(crate) const SYNAPSE_WEIGHT_LOG_NORMAL_SIGMA: f32 = 0.8;
pub(crate) const INITIAL_SYNAPSE_EXCITATORY_PROBABILITY: f32 = 0.8;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TopologyGenes {
    pub visual_receptors: Vec<VisualReceptor>,
    pub recurrent_inputs: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PlasticityGenes {
    pub hebb_eta_gain: f32,
    pub eligibility_retention: f32,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct HiddenGene {
    pub bias: f32,
    pub log_time_constant: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct BrainTopology {
    pub inter: Vec<HiddenGene>,
    pub action_biases: [f32; ActionType::ALL.len()],

    pub edges: Vec<SynapseGene>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SynapseGene {
    pub pre_neuron_id: NeuronId,
    pub post_neuron_id: NeuronId,
    pub weight: f32,
}

impl SynapseGene {
    pub fn key(&self) -> (NeuronId, NeuronId) {
        (self.pre_neuron_id, self.post_neuron_id)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OrganismGenome {
    pub topology: TopologyGenes,
    pub lifecycle: LifecycleGenes,
    pub plasticity: PlasticityGenes,
    pub brain: BrainTopology,
}

impl OrganismGenome {
    #[cfg(test)]
    pub fn test_fixture() -> Self {
        Self {
            topology: TopologyGenes {
                visual_receptors: vec![VisualReceptor::default()],
                recurrent_inputs: false,
            },
            lifecycle: LifecycleGenes {
                body_color: kernel::RgbColor::default(),
                body_mass: 300,
                max_organism_age: 500,
            },
            plasticity: PlasticityGenes {
                hebb_eta_gain: 0.0,
                eligibility_retention: 0.9,
            },
            brain: BrainTopology {
                inter: vec![HiddenGene {
                    bias: 0.0,
                    log_time_constant: 0.0,
                }],
                action_biases: [0.0; ActionType::ALL.len()],
                edges: Vec::new(),
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GenomeSettings {
    pub num_neurons: u32,
    pub num_synapses: u32,
    pub recurrent_inputs: bool,
    pub body_mass: u32,
    pub max_organism_age: u32,
    pub hebb_eta_gain: f32,
    pub eligibility_retention: f32,
}

impl Default for GenomeSettings {
    fn default() -> Self {
        Self {
            num_neurons: 0,
            num_synapses: 10,
            recurrent_inputs: false,
            body_mass: 300,
            max_organism_age: 1000,
            hebb_eta_gain: 0.02,
            eligibility_retention: 0.95,
        }
    }
}

impl Constants for GenomeSettings {
    fn validate(&self) -> Result<(), String> {
        if !self.hebb_eta_gain.is_finite() || self.hebb_eta_gain < 0.0 {
            return Err("genome.hebb_eta_gain must be finite and >= 0".into());
        }
        if !(0.0..=1.0).contains(&self.eligibility_retention) {
            return Err("genome.eligibility_retention must be in [0, 1]".into());
        }
        if self.max_organism_age == 0 {
            return Err("genome.max_organism_age must be positive".into());
        }
        if !(MIN_BODY_MASS..=MAX_BODY_MASS).contains(&self.body_mass) {
            return Err(format!(
                "genome.body_mass must be in [{MIN_BODY_MASS}, {MAX_BODY_MASS}]"
            ));
        }
        Ok(())
    }
}

impl parts::Genome for OrganismGenome {
    type Settings = GenomeSettings;

    const TRAITS: &'static [Trait<Self>] = &[
        Trait {
            name: "num_neurons",
            group: "topology",
            read: |g| g.brain.inter.len() as f64,
        },
        Trait {
            name: "num_synapses",
            group: "topology",
            read: |g| g.brain.edges.len() as f64,
        },
        Trait {
            name: "num_receptors",
            group: "topology",
            read: |g| g.topology.visual_receptors.len() as f64,
        },
        Trait {
            name: "receptor_focus",
            group: "topology",
            read: |g| {
                let receptors = &g.topology.visual_receptors;
                let total: f64 = receptors.iter().map(|r| f64::from(r.focus)).sum();
                total.max(0.0) / receptors.len().max(1) as f64
            },
        },
        Trait {
            name: "recurrent_inputs",
            group: "topology",
            read: |g| f64::from(g.topology.recurrent_inputs),
        },
        Trait {
            name: "body_mass",
            group: "lifecycle",
            read: |g| g.lifecycle.body_mass as f64,
        },
        Trait {
            name: "max_organism_age",
            group: "lifecycle",
            read: |g| g.lifecycle.max_organism_age as f64,
        },
        Trait {
            name: "hebb_eta_gain",
            group: "plasticity",
            read: |g| g.plasticity.hebb_eta_gain as f64,
        },
        Trait {
            name: "eligibility_retention",
            group: "plasticity",
            read: |g| g.plasticity.eligibility_retention as f64,
        },
    ];

    fn founder(settings: &GenomeSettings, rng: &mut impl Rng) -> Self {
        founder::generate(settings, rng)
    }

    fn valid(&self) -> bool {
        validation::valid(self)
    }

    fn body(&self) -> &LifecycleGenes {
        &self.lifecycle
    }

    fn receptors(&self) -> &[VisualReceptor] {
        &self.topology.visual_receptors
    }
}

pub(crate) fn constrain_weight(weight: f32) -> f32 {
    if weight == 0.0 {
        return SYNAPSE_STRENGTH_MIN;
    }
    weight
        .abs()
        .clamp(SYNAPSE_STRENGTH_MIN, SYNAPSE_STRENGTH_MAX)
        .copysign(weight)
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

fn sample_body_color<R: Rng + ?Sized>(rng: &mut R) -> kernel::RgbColor {
    kernel::RgbColor {
        r: rng.random::<f32>(),
        g: rng.random::<f32>(),
        b: rng.random::<f32>(),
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

pub(crate) fn perturb_clamped<R: Rng + ?Sized>(
    value: f32,
    stddev: f32,
    min: f32,
    max: f32,
    rng: &mut R,
) -> f32 {
    let normal = standard_normal(rng);
    (value + normal * stddev).clamp(min, max)
}

pub(crate) fn standard_normal<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    StandardNormal.sample(rng)
}
