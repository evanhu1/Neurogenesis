use crate::{Brain as Mind, OrganismState, Settings, World};
use kernel::{Data, Item, OrganismId, RgbColor, Space, Vec3};
use rand::Rng;
use serde::{Deserialize, Serialize};
use strum::VariantArray;

mod network;

pub use network::*;

pub trait Constants: Data + Default {
    fn validate(&self) -> Result<(), String>;
}

pub trait Environment: Data {
    type Settings: Constants;

    fn width(settings: &Self::Settings) -> u32;
    fn founders(settings: &Self::Settings) -> u32;
    fn begin(settings: &Self::Settings, world: &mut World) -> Self;
    fn renew(&mut self, settings: &Self::Settings, world: &mut World);
    fn eaten(&mut self, settings: &Self::Settings, turn: u64, food: &Food);
    fn remains(energy: f32) -> f32;
    fn regrowing(&self) -> usize;
}

pub trait Genome: Data + 'static {
    type Settings: Constants;
    const TRAITS: &'static [Trait<Self>];

    fn founder(settings: &Self::Settings, rng: &mut impl Rng) -> Self;
    fn valid(&self) -> bool;
    fn body(&self) -> &LifecycleGenes;
    fn receptors(&self) -> &[VisualReceptor];
}

pub trait Mutation: Constants {
    fn mutate(&self, genome: &mut crate::Genome, rng: &mut impl Rng);
}

pub trait Brain: Data {
    type Settings: Constants;
    type Scratch: Default + Send;

    fn grow(genome: &crate::Genome) -> Self;
    fn think(&mut self, senses: &Senses, scratch: &mut Self::Scratch) -> Drives;
    fn learn(
        &mut self,
        genome: &crate::Genome,
        age: u64,
        settings: &Self::Settings,
        scratch: &mut Self::Scratch,
    );
    fn upkeep(&self) -> f32;
    fn valid(&self, genome: &crate::Genome, settings: &Self::Settings) -> bool;

    fn network(&self) -> Option<&BrainState> {
        None
    }
    fn learning_rate(_: &crate::Genome, _age: u64, _: &Self::Settings) -> f32 {
        0.0
    }
}

pub trait Organism: Sized {
    type Settings: Constants;
    type Scratch: Default + Send;

    fn develop(genome: &crate::Genome, settings: &Self::Settings) -> Life;
    fn upkeep(&self, settings: &Self::Settings) -> f32;
    fn decide(
        &mut self,
        space: &Space,
        settings: &Settings,
        scratch: &mut Self::Scratch,
        key: u64,
    ) -> Choice;
    fn rest(&mut self);
    fn eat(&mut self, kind: FoodKind, energy: f32);
    fn hit(&mut self, strength: f32, luck: f32) -> Hit;
    fn valid(&self, settings: &Settings) -> bool;
    fn limits(settings: &Self::Settings) -> Limits;
}

pub trait Reproduction {
    fn site(parent: &OrganismState, space: &Space, fee: f32) -> Option<Vec3>;
    fn investment(energy: f32) -> f32;
    fn genome(parent: &OrganismState, seed: u64, mutation: &impl Mutation) -> crate::Genome;
}

pub struct Trait<G> {
    pub name: &'static str,
    pub group: &'static str,
    pub read: fn(&G) -> f64,
}

pub struct Senses<'a> {
    pub energy: f32,
    pub health: f32,
    pub sight: &'a [Vec3],
}

pub type Drives = [f32; ActionType::ALL.len()];

pub fn bounded([thrust, yaw, pitch, mouth, reproduce]: Drives) -> Drives {
    let scale = (yaw * yaw + pitch * pitch).sqrt().max(1.0);
    [
        thrust.clamp(0.0, 1.0),
        yaw / scale,
        pitch / scale,
        mouth.clamp(-1.0, 1.0),
        reproduce.clamp(0.0, 1.0),
    ]
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct VisualReceptor {
    pub axis: Vec3,
    pub focus: f32,
}

impl Default for VisualReceptor {
    fn default() -> Self {
        Self {
            axis: Vec3::X,
            focus: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LifecycleGenes {
    pub body_color: RgbColor,

    pub body_mass: u32,
    pub max_organism_age: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Life {
    pub health: f32,
    pub max_health: f32,
    pub damage_taken_last_turn: f32,
    pub plant_consumptions_count: u64,
    pub prey_consumptions_count: u64,
    pub last_motors: MotorCommand,
    pub base_metabolic_cost: f32,
    #[cfg(feature = "instrumentation")]
    #[serde(default)]
    pub inter_ema: Vec<f32>,
    pub sight: Vec<Vec3>,
    pub drives: Drives,
    pub brain: Mind,
}

impl Life {
    pub fn new(genome: &crate::Genome, brain: Mind) -> Self {
        let max_health = genome.body().body_mass as f32;
        Self {
            health: max_health,
            max_health,
            damage_taken_last_turn: 0.0,
            plant_consumptions_count: 0,
            prey_consumptions_count: 0,
            last_motors: MotorCommand::default(),
            base_metabolic_cost: 0.0,
            #[cfg(feature = "instrumentation")]
            inter_ema: Vec::new(),
            sight: Vec::new(),
            drives: Drives::default(),
            brain,
        }
    }

    pub fn consumptions_count(&self) -> u64 {
        self.plant_consumptions_count + self.prey_consumptions_count
    }
}

pub struct Choice {
    pub command: MotorCommand,
    pub food_in_range: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hit {
    Missed,
    Wounded,
    Killed,
}

#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub sight: f32,
    pub reach: f32,
    pub half_angle_deg: f32,
    pub motor_energy_cost: f32,
}

impl Limits {
    pub(crate) fn cos_squared(&self) -> f32 {
        self.half_angle_deg.to_radians().cos().powi(2)
    }
}

pub type Food = Item<FoodKind>;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum FoodKind {
    Plant,
    Corpse,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct MetricsSnapshot {
    pub turns: u64,
    pub organisms: u32,
    pub actions_applied_last_turn: u64,
    pub consumptions_last_turn: u64,
    pub predations_last_turn: u64,
    pub total_consumptions: u64,
    pub reproductions_last_turn: u64,
    pub starvations_last_turn: u64,
    pub age_deaths_last_turn: u64,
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
