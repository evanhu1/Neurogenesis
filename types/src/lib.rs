#[cfg(feature = "profiling")]
pub mod profiling;
mod space;
pub use config::{
    EvolutionConfig, LearningConfig, SeedGenomeConfig, WorldConfig, MAX_BODY_MASS,
    MAX_MUTATED_LIFESPAN, MAX_VISION_DISTANCE, MIN_BODY_MASS, MIN_VISION_DISTANCE,
};
use serde::{Deserialize, Serialize};
pub use space::*;
use strum::VariantArray;

macro_rules! id_newtype {
    ($name:ident, $inner:ty) => {
        #[derive(
            Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord,
        )]
        pub struct $name(pub $inner);
    };
}

id_newtype!(OrganismId, u64);
id_newtype!(SpeciesId, u64);
id_newtype!(NeuronId, u32);
id_newtype!(FoodId, u64);

pub const INTER_NEURON_ID_BASE: u32 = 1000;
pub const ACTION_NEURON_ID_BASE: u32 = 2000;
pub const MAX_INTER_NEURONS: u32 = ACTION_NEURON_ID_BASE - INTER_NEURON_ID_BASE;
pub const MAX_VISUAL_RECEPTORS: usize = 32;
pub const MAX_RECEPTOR_FOCUS: f32 = 32.0;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum FoodKind {
    #[default]
    Plant,
    Corpse,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, VariantArray)]
pub enum ActionType {
    Thrust,
    Yaw,
    Pitch,
    Mouth,
    Reproduce,
}

impl ActionType {
    pub const ALL: &'static [Self] = Self::VARIANTS;

    pub const fn index(self) -> usize {
        self as usize
    }

    pub fn from_neuron_id(id: NeuronId) -> Option<Self> {
        id.action_index().map(|index| Self::ALL[index])
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum MouthAction {
    Eat,
    Attack,
}

#[derive(Debug, Default, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct MotorCommand {
    pub thrust: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub mouth: Option<MouthAction>,
    pub reproduce: bool,
}

impl MotorCommand {
    pub fn effort(self) -> f32 {
        self.thrust
            + (self.yaw * self.yaw + self.pitch * self.pitch).sqrt()
            + f32::from(self.mouth.is_some())
            + f32::from(self.reproduce)
    }

    pub fn count(self) -> u64 {
        u64::from(self.thrust > 0.0)
            + u64::from(self.yaw != 0.0)
            + u64::from(self.pitch != 0.0)
            + u64::from(self.mouth.is_some())
            + u64::from(self.reproduce)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionRecord {
    pub organism_id: OrganismId,
    pub motors: MotorCommand,
    pub moved: bool,
    pub mouth_succeeded: bool,
    pub reproduction_available: bool,
    pub prey_in_reach: bool,
    pub meal: Option<FoodKind>,
    pub food_in_range: bool,
    pub age_turns: u64,
    pub utilization: f32,
    pub consumptions_count: u64,
    pub plant_consumptions_count: u64,
    pub prey_consumptions_count: u64,
}

#[cfg(feature = "instrumentation")]
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct OrganismInstrumentationState {
    pub inter_ema: Vec<f32>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum NeuronType {
    Sensory,
    Inter,
    Action,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Default)]
pub struct RgbColor {
    pub r: f32,
    pub g: f32,
    pub b: f32,
}

impl RgbColor {
    pub fn clamped(self) -> Self {
        Self {
            r: self.r.clamp(0.0, 1.0),
            g: self.g.clamp(0.0, 1.0),
            b: self.b.clamp(0.0, 1.0),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "entity_type", content = "id")]
pub enum EntityId {
    Organism(OrganismId),
    Food(FoodId),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct ReproductionEvent {
    pub parent_id: OrganismId,
    pub parent_species_id: SpeciesId,
    pub parent_age_turns: u64,
    pub parent_generation: u64,
    pub investment_energy: f32,
    pub parent_energy_after_event: f32,
    pub child_id: OrganismId,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, VariantArray)]
pub enum VisionChannel {
    Red,
    Green,
    Blue,
}

impl VisionChannel {
    pub const ALL: &'static [Self] = Self::VARIANTS;
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "receptor_type")]
pub enum SensoryReceptor {
    Vision {
        receptor: u32,
        channel: VisionChannel,
    },
    ContactAhead,
    Energy,
    Health,
    EnergyDelta,
    LastThrust,
    LastMouth,
    ReproductionReady,
}

impl SensoryReceptor {
    pub fn requires_recurrence(self) -> bool {
        matches!(self, Self::LastThrust | Self::LastMouth)
    }

    const SCALARS: &'static [Self] = &[
        Self::ContactAhead,
        Self::Energy,
        Self::Health,
        Self::EnergyDelta,
        Self::LastThrust,
        Self::LastMouth,
        Self::ReproductionReady,
    ];
    pub const SCALAR_COUNT: u32 = Self::SCALARS.len() as u32;
    pub const CHANNEL_COUNT: u32 = VisionChannel::ALL.len() as u32;

    pub const fn count(receptors: usize) -> u32 {
        Self::SCALAR_COUNT + receptors as u32 * Self::CHANNEL_COUNT
    }

    pub fn ordered(receptors: usize) -> impl Iterator<Item = Self> {
        (0..Self::count(receptors)).map(Self::from_index)
    }

    pub fn from_neuron_id(id: NeuronId) -> Option<Self> {
        (id.0 < Self::count(MAX_VISUAL_RECEPTORS)).then(|| Self::from_index(id.0))
    }

    fn from_index(index: u32) -> Self {
        match index.checked_sub(Self::SCALAR_COUNT) {
            None => Self::SCALARS[index as usize],
            Some(input) => Self::Vision {
                receptor: input / Self::CHANNEL_COUNT,
                channel: VisionChannel::ALL[(input % Self::CHANNEL_COUNT) as usize],
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{NeuronId, SensoryReceptor, VisionChannel};

    #[test]
    fn sensory_receptors_include_scalars_plus_rgb_per_visual_receptor() {
        let receptors = SensoryReceptor::ordered(2).collect::<Vec<_>>();
        let mut expected = vec![
            SensoryReceptor::ContactAhead,
            SensoryReceptor::Energy,
            SensoryReceptor::Health,
            SensoryReceptor::EnergyDelta,
            SensoryReceptor::LastThrust,
            SensoryReceptor::LastMouth,
            SensoryReceptor::ReproductionReady,
        ];
        for receptor in 0..2 {
            for channel in [
                VisionChannel::Red,
                VisionChannel::Green,
                VisionChannel::Blue,
            ] {
                expected.push(SensoryReceptor::Vision { receptor, channel });
            }
        }
        assert_eq!(receptors, expected);
        for (id, receptor) in receptors.into_iter().enumerate() {
            assert_eq!(
                SensoryReceptor::from_neuron_id(NeuronId(id as u32)),
                Some(receptor)
            );
        }
    }
}

pub fn inter_neuron_id(index: u32) -> NeuronId {
    NeuronId(INTER_NEURON_ID_BASE + index)
}

pub fn action_neuron_id(index: usize) -> NeuronId {
    NeuronId(ACTION_NEURON_ID_BASE + index as u32)
}

impl NeuronId {
    pub fn inter_index(self, count: usize) -> Option<usize> {
        let index = self.0.checked_sub(INTER_NEURON_ID_BASE)? as usize;
        (index < count).then_some(index)
    }

    pub fn action_index(self) -> Option<usize> {
        let index = self.0.checked_sub(ACTION_NEURON_ID_BASE)? as usize;
        (index < ActionType::ALL.len()).then_some(index)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TopologyGenes {
    pub visual_receptors: Vec<VisualReceptor>,
    pub vision_distance: u32,
    pub recurrent_inputs: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LifecycleGenes {
    pub body_color: RgbColor,

    pub body_mass: u32,
    pub max_organism_age: u32,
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

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OrganismGenome {
    pub topology: TopologyGenes,
    pub lifecycle: LifecycleGenes,
    pub plasticity: PlasticityGenes,
    pub brain: BrainTopology,
}

impl OrganismGenome {
    pub fn test_fixture() -> Self {
        Self {
            topology: TopologyGenes {
                visual_receptors: vec![VisualReceptor::default()],
                vision_distance: 2,
                recurrent_inputs: false,
            },
            lifecycle: LifecycleGenes {
                body_color: RgbColor::default(),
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
pub struct SynapseEdge {
    pub pre_neuron_id: NeuronId,
    pub post_neuron_id: NeuronId,
    pub weight: f32,
    #[serde(default)]
    pub eligibility: f32,
    #[serde(default)]
    pub pending_coactivation: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NeuronState {
    pub neuron_id: NeuronId,
    pub neuron_type: NeuronType,
    pub bias: f32,
    pub activation: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SensoryNeuronState {
    pub neuron: NeuronState,
    #[serde(flatten)]
    pub receptor: SensoryReceptor,
    pub synapses: Vec<SynapseEdge>,
    #[serde(default)]
    pub action_synapse_start: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InterNeuronState {
    pub neuron: NeuronState,
    #[serde(default)]
    pub state: f32,
    pub alpha: f32,
    pub synapses: Vec<SynapseEdge>,
    #[serde(default)]
    pub action_synapse_start: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ActionNeuronState {
    pub neuron_id: NeuronId,
    pub activation: f32,
    pub action_type: ActionType,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BrainState {
    pub sensory: Vec<SensoryNeuronState>,
    pub inter: Vec<InterNeuronState>,
    pub action: Vec<ActionNeuronState>,
    pub synapse_count: u32,
    #[serde(default)]
    pub sensory_mean_activation: Vec<f32>,
    #[serde(default)]
    pub inter_mean_activation: Vec<f32>,
    #[serde(default)]
    pub action_mean_activation: Vec<f32>,
    #[serde(default)]
    pub means_initialized: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OrganismState {
    pub id: OrganismId,
    pub species_id: SpeciesId,
    pub position: Vec3,
    #[serde(default)]
    pub generation: u64,
    pub age_turns: u64,
    pub facing: Orientation,
    pub energy: f32,
    #[serde(default)]
    pub health: f32,
    #[serde(default)]
    pub max_health: f32,
    #[serde(default)]
    pub energy_at_last_sensing: f32,
    #[serde(default)]
    pub damage_taken_last_turn: f32,
    #[serde(default)]
    pub consumptions_count: u64,
    #[serde(default)]
    pub plant_consumptions_count: u64,
    #[serde(default)]
    pub prey_consumptions_count: u64,
    pub reproductions_count: u64,
    #[serde(default)]
    pub last_motors: MotorCommand,
    #[serde(default)]
    pub base_metabolic_cost: f32,
    #[cfg(feature = "instrumentation")]
    #[serde(default)]
    pub instrumentation: OrganismInstrumentationState,
    pub brain: BrainState,
    pub genome: OrganismGenome,
}

pub enum OrganismOrigin {
    Founder,
    Offspring {
        species_id: SpeciesId,
        generation: u64,
        energy: f32,
    },
}

impl OrganismState {
    pub fn new(
        id: OrganismId,
        position: Vec3,
        facing: Orientation,
        origin: OrganismOrigin,
        brain: BrainState,
        genome: OrganismGenome,
    ) -> Self {
        let max_health = genome.lifecycle.body_mass as f32;
        let (species_id, generation, energy) = match origin {
            OrganismOrigin::Founder => (SpeciesId(id.0), 0, max_health),
            OrganismOrigin::Offspring {
                species_id,
                generation,
                energy,
            } => (species_id, generation, energy),
        };
        Self {
            id,
            species_id,
            position,
            generation,
            age_turns: 0,
            facing,
            energy,
            health: max_health,
            max_health,
            energy_at_last_sensing: energy,
            damage_taken_last_turn: 0.0,
            consumptions_count: 0,
            plant_consumptions_count: 0,
            prey_consumptions_count: 0,
            reproductions_count: 0,
            last_motors: MotorCommand::default(),
            base_metabolic_cost: 0.0,
            #[cfg(feature = "instrumentation")]
            instrumentation: Default::default(),
            brain,
            genome,
        }
    }
}

pub fn color_hue(c: RgbColor) -> f32 {
    let two_r_minus_g_minus_b = 2.0 * c.r - c.g - c.b;
    let sqrt3_g_minus_b = 3.0_f32.sqrt() * (c.g - c.b);
    if two_r_minus_g_minus_b == 0.0 && sqrt3_g_minus_b == 0.0 {
        return 0.0;
    }
    sqrt3_g_minus_b.atan2(two_r_minus_g_minus_b)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FoodState {
    pub id: FoodId,
    pub position: Vec3,
    pub energy: f32,
    #[serde(default)]
    pub kind: FoodKind,
    pub color: RgbColor,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct MetricsSnapshot {
    pub turns: u64,
    pub organisms: u32,
    pub synapse_ops_last_turn: u64,
    pub actions_applied_last_turn: u64,
    pub consumptions_last_turn: u64,
    pub predations_last_turn: u64,
    pub total_consumptions: u64,
    pub reproductions_last_turn: u64,
    pub starvations_last_turn: u64,
    pub age_deaths_last_turn: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorldSnapshot {
    pub turn: u64,
    pub rng_seed: u64,
    pub config: WorldConfig,
    pub organisms: Vec<OrganismState>,
    pub foods: Vec<FoodState>,
    pub metrics: MetricsSnapshot,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OrganismMove {
    pub id: OrganismId,
    pub from: Vec3,
    pub to: Vec3,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct OrganismFacing {
    pub id: OrganismId,
    pub facing: Orientation,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct RemovedEntityPosition {
    pub entity_id: EntityId,
    pub position: Vec3,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct TickDelta {
    pub turn: u64,
    pub moves: Vec<OrganismMove>,
    pub facing_updates: Vec<OrganismFacing>,
    pub removed_positions: Vec<RemovedEntityPosition>,
    pub spawned: Vec<OrganismState>,
    pub reproduction_events: Vec<ReproductionEvent>,
    pub food_spawned: Vec<FoodState>,
    pub metrics: MetricsSnapshot,
}

pub const PLANT_COLOR: RgbColor = RgbColor {
    r: 0.0,
    g: 1.0,
    b: 0.0,
};
