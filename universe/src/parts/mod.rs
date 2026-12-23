use crate::vicinity::Vicinity;
use crate::{Brain as Mind, OrganismState, Settings, World};
use kernel::{Data, EntityId, Item, ItemId, OrganismId, RgbColor, Space, Vec3};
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
    fn vents(&self) -> &[Vec3];
    fn fertility(&self, settings: &Self::Settings, position: Vec3) -> f32;
    fn sunlight(settings: &Self::Settings, turn: u64) -> Sunlight;
    fn confine(position: Vec3, width: f32) -> Vec3;
}

pub trait Genome: Data + 'static {
    type Settings: Constants;
    const TRAITS: &'static [Trait<Self>];

    fn founder(settings: &Self::Settings, rng: &mut impl Rng) -> Self;
    fn valid(&self) -> bool;
    fn body(&self) -> &LifecycleGenes;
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
        around: &Surroundings,
        settings: &Settings,
        scratch: &mut Self::Scratch,
        key: u64,
    ) -> Choice;
    fn presence(&self) -> Presence;
    fn swim(&self, thrust: f32) -> f32;
    fn rest(&mut self);
    fn digest(&mut self);
    fn eat(&mut self, kind: FoodKind, energy: f32);
    fn mouthful(&self) -> f32;
    fn room(&self) -> f32;
    fn lunge(&self) -> f32;
    fn dodge(&self) -> f32;
    fn bite(&self) -> f32;
    fn hit(&mut self, bite: f32) -> f32;
    fn flesh(&self) -> f32;
    fn valid(&self, settings: &Settings) -> bool;
    fn limits(settings: &Self::Settings) -> Limits;
}

pub trait Reproduction {
    fn site(parent: &OrganismState, space: &Space, fee: f32) -> Option<Vec3>;
    fn investment(energy: f32) -> f32;
    fn mate<'a>(parent: &OrganismState, world: &'a World) -> Option<&'a OrganismState>;
    fn genome(
        parent: &OrganismState,
        mate: Option<&OrganismState>,
        seed: u64,
        mutation: &impl Mutation,
    ) -> crate::Genome;
}

pub struct Trait<G> {
    pub name: &'static str,
    pub group: &'static str,
    pub read: fn(&G) -> f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Sunlight {
    pub hour: f32,
    pub brightness: f32,
    pub surface: f32,
    pub clarity: f32,
}

impl Sunlight {
    pub fn at(&self, position: Vec3) -> f32 {
        self.brightness * ((position.y - self.surface) / self.clarity).exp()
    }
}

pub struct Surroundings<'a> {
    pub sunlight: Sunlight,
    pub space: &'a Space,
    pub bodies: &'a [Presence],
    pub foods: &'a [Food],
    pub near_bodies: &'a Vicinity<{ Presence::TRAITS }>,
    pub near_foods: &'a Vicinity<{ FoodKind::COUNT }>,
}

impl Surroundings<'_> {
    pub fn body(&self, id: OrganismId) -> Option<&Presence> {
        let index = self.bodies.binary_search_by_key(&id, |body| body.id);
        index.ok().map(|index| &self.bodies[index])
    }

    pub fn food(&self, id: ItemId) -> Option<&Food> {
        let index = self.foods.binary_search_by_key(&id, |food| food.id);
        index.ok().map(|index| &self.foods[index])
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Presence {
    pub id: OrganismId,
    pub position: Vec3,
    pub mass: f32,
    pub appetite: f32,
    pub scent: Vec3,
    pub wake: f32,
    pub blood: f32,
    pub heading: Vec3,
}

impl Presence {
    pub const TRAITS: usize = 10;

    pub fn traits(&self) -> [f32; Self::TRAITS] {
        let [red, green, blue] = self.scent.to_array();
        let [x, y, z] = self.heading.to_array();
        [
            self.mass,
            self.appetite,
            red,
            green,
            blue,
            self.wake,
            self.blood,
            x,
            y,
            z,
        ]
    }
}

pub type Senses = [f32; SensoryReceptor::ALL.len()];
pub type Drives = [f32; ActionType::ALL.len()];

pub fn bounded(drives: Drives) -> Drives {
    let [thrust, yaw, pitch, _, reproduce, ..] = drives;
    let mut bounded = drives.map(|drive| drive.clamp(-1.0, 1.0));
    bounded[ActionType::Thrust.index()] = thrust.clamp(0.0, 1.0);
    bounded[ActionType::Reproduce.index()] = reproduce.clamp(0.0, 1.0);
    let [yaw, pitch] = turn(yaw, pitch);
    bounded[ActionType::Yaw.index()] = yaw;
    bounded[ActionType::Pitch.index()] = pitch;
    bounded
}

pub fn turn(yaw: f32, pitch: f32) -> [f32; 2] {
    let scale = (yaw * yaw + pitch * pitch).sqrt().max(1.0);
    [yaw / scale, pitch / scale]
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
pub struct Smell {
    pub level: f32,
    pub ahead: f32,
    pub right: f32,
    pub up: f32,
}

pub type Smells = [Smell; Signal::ALL.len()];

impl Smell {
    pub fn pull(&self) -> f32 {
        (self.ahead * self.ahead + self.right * self.right + self.up * self.up).sqrt()
    }
}

pub fn lure(drives: &Drives, smells: &Smells) -> (Signal, f32) {
    let want = |signal: Signal| drives[ActionType::MOTORS + signal as usize];
    let pull = |signal: Signal| (want(signal) * smells[signal as usize].pull()).abs();
    let signals = Signal::ALL.iter().copied();
    let strongest = signals.max_by(|&a, &b| pull(a).total_cmp(&pull(b)));
    strongest.map_or((Signal::Food, 0.0), |signal| (signal, want(signal)))
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LifecycleGenes {
    pub scent: RgbColor,
    pub diet: f32,
    pub body_mass: u32,
    pub max_organism_age: u32,
}

impl LifecycleGenes {
    pub fn digests(&self, kind: FoodKind) -> f32 {
        match kind {
            FoodKind::Plant => (1.0 - self.diet).powi(2),
            FoodKind::Corpse => self.diet.powi(2),
        }
    }

    pub fn length(&self) -> f32 {
        (self.body_mass as f32 / REFERENCE_MASS).cbrt()
    }
}

pub const REFERENCE_MASS: f32 = 300.0;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Life {
    pub health: f32,
    pub max_health: f32,
    pub gut: f32,
    pub damage_taken_last_turn: f32,
    pub plant_consumptions_count: u64,
    pub prey_consumptions_count: u64,
    pub last_motors: MotorCommand,
    pub base_metabolic_cost: f32,
    #[cfg(feature = "instrumentation")]
    #[serde(default)]
    pub inter_ema: Vec<f32>,
    pub smells: Smells,
    pub drives: Drives,
    pub brain: Mind,
}

impl Life {
    pub fn new(genome: &crate::Genome, brain: Mind) -> Self {
        let max_health = genome.body().body_mass as f32;
        Self {
            health: max_health,
            max_health,
            gut: 0.0,
            damage_taken_last_turn: 0.0,
            plant_consumptions_count: 0,
            prey_consumptions_count: 0,
            last_motors: MotorCommand::default(),
            base_metabolic_cost: 0.0,
            #[cfg(feature = "instrumentation")]
            inter_ema: Vec::new(),
            smells: Smells::default(),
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
    pub food_in_reach: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub reach: f32,
    pub half_angle_deg: f32,
    pub motor_energy_cost: f32,
}

impl Limits {
    pub(crate) fn touched(&self, organism: &OrganismState, space: &Space) -> Option<EntityId> {
        let reach = self.reach * organism.genome.body().length();
        let cos_squared = self.half_angle_deg.to_radians().cos().powi(2);
        space.nearest_ahead(organism, reach, cos_squared)
    }
}

pub type Food = Item<FoodKind>;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum FoodKind {
    Plant,
    Corpse,
}

impl FoodKind {
    pub const COUNT: usize = 2;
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
    WantFood,
    WantKin,
    WantThreat,
    WantLight,
}

impl ActionType {
    pub const ALL: &'static [Self] = Self::VARIANTS;
    pub const MOTORS: usize = Self::ALL.len() - Signal::ALL.len();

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

const DRAG: f32 = 3.0;
const TWIST: f32 = 0.05;
const CHEW: f32 = 0.1;

impl MotorCommand {
    pub fn effort(self) -> f32 {
        self.thrust.powf(DRAG)
            + TWIST * (self.yaw * self.yaw + self.pitch * self.pitch)
            + CHEW * f32::from(self.mouth.is_some())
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
    pub food_in_reach: bool,
    pub age_turns: u64,
    pub utilization: f32,
    pub consumptions_count: u64,
    pub plant_consumptions_count: u64,
    pub prey_consumptions_count: u64,
}
