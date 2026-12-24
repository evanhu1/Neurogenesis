use kernel::{ItemId, OrganismId, Orientation, RgbColor, Vec3};
use serde::{Deserialize, Serialize};
use strum::VariantArray;
use universe::parts::{Action, Cues, Drives, Meals, Motors, Senses};
use universe::{Food, FoodKind, Genome, Simulation, TickDelta};
use views::LiveInstinct;

pub const MAX_FOUNDERS: usize = 32;
const FAINT_PULL: f32 = 0.05;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ApiError {
    pub code: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorldOrganismState {
    pub id: OrganismId,
    pub position: Vec3,
    pub generation: u64,
    pub age_turns: u64,
    pub facing: Orientation,
    pub energy: f32,
    pub bitten: f32,
    #[serde(flatten)]
    pub meals: Meals,
    pub reproductions_count: u64,
    #[serde(flatten)]
    pub act: Act,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Act {
    pub scent: f32,
    pub mouth: f32,
    pub thrust: f32,
    pub lure: Option<Action>,
    pub pull: f32,
}

impl From<&universe::OrganismState> for Act {
    fn from(organism: &universe::OrganismState) -> Self {
        let (life, motors) = (&organism.life, &organism.life.motors);
        let pulls = Action::VARIANTS.iter().zip(life.drives).zip(&life.cues);
        let (lure, pull) = pulls
            .map(|((&action, want), way)| (action, want * way.length()))
            .max_by(|(_, one), (_, other)| one.abs().total_cmp(&other.abs()))
            .expect("cues to follow");
        Self {
            scent: motors.skin,
            mouth: motors.mouth,
            thrust: motors.thrust,
            lure: (pull.abs() > FAINT_PULL).then_some(lure),
            pull,
        }
    }
}

impl From<&universe::OrganismState> for WorldOrganismState {
    fn from(organism: &universe::OrganismState) -> Self {
        let life = &organism.life;
        Self {
            id: organism.id,
            position: organism.position,
            generation: organism.generation,
            age_turns: organism.age_turns,
            facing: organism.facing,
            energy: organism.energy,
            bitten: life.bitten,
            meals: life.meals,
            reproductions_count: organism.reproductions_count,
            act: organism.into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FoodState {
    pub id: ItemId,
    pub position: Vec3,
    pub energy: f32,
    pub kind: FoodKind,
    pub color: RgbColor,
}

impl From<&Food> for FoodState {
    fn from(food: &Food) -> Self {
        Self {
            id: food.id,
            position: food.position,
            energy: food.energy,
            kind: food.kind,
            color: food.color,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorldSnapshotView {
    pub turn: u64,
    pub rng_seed: u64,
    pub width: f32,
    pub organism_radius: f32,
    pub food_radius: f32,
    pub organisms: Vec<WorldOrganismState>,
    pub foods: Vec<FoodState>,
}

impl From<&Simulation> for WorldSnapshotView {
    fn from(sim: &Simulation) -> Self {
        let organisms = sim.organisms().iter().map(WorldOrganismState::from);
        Self {
            turn: sim.turn(),
            rng_seed: sim.seed(),
            width: sim.world().width(),
            organism_radius: kernel::ORGANISM_RADIUS,
            food_radius: kernel::ITEM_RADIUS,
            organisms: organisms.collect(),
            foods: sim.items().iter().map(FoodState::from).collect(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Vitals(
    OrganismId,
    Vec3,
    Orientation,
    f32,
    f32,
    u32,
    u32,
    u32,
    u64,
    f32,
    f32,
    f32,
    Option<Action>,
    f32,
);

impl From<&universe::OrganismState> for Vitals {
    fn from(organism: &universe::OrganismState) -> Self {
        let life = &organism.life;
        let act = Act::from(organism);
        Self(
            organism.id,
            organism.position,
            organism.facing,
            organism.energy,
            life.bitten,
            life.meals.plankton,
            life.meals.remains,
            life.meals.prey,
            organism.reproductions_count,
            act.scent,
            act.mouth,
            act.thrust,
            act.lure,
            act.pull,
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TickDeltaView {
    pub turn: u64,
    pub vitals: Vec<Vitals>,
    pub spawned: Vec<WorldOrganismState>,
    pub food_removed: Vec<ItemId>,
    pub food_spawned: Vec<FoodState>,
    pub food_energies: Vec<f32>,
}

impl TickDeltaView {
    pub fn new(delta: TickDelta, sim: &Simulation) -> Self {
        let newborns = sim.world().newborns().iter();
        Self {
            turn: delta.turn,
            vitals: sim.organisms().iter().map(Vitals::from).collect(),
            spawned: newborns.map(WorldOrganismState::from).collect(),
            food_removed: delta.items_removed,
            food_spawned: delta.items_added.iter().map(FoodState::from).collect(),
            food_energies: sim.items().iter().map(|food| food.energy).collect(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", content = "data")]
#[allow(clippy::large_enum_variant)]
pub enum StreamFrame {
    StateSnapshot(WorldSnapshotView),
    TickDelta(TickDeltaView),
    OrganismDetail(OrganismDetail),
    Saved { turn: u64 },
    Error(ApiError),
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
pub enum StreamControl {
    Focus { id: Option<OrganismId> },
    Speed { tps: u32 },
    Seen,
    Pause,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TraitValue {
    pub name: String,
    pub value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OrganismState {
    #[serde(flatten)]
    pub body: WorldOrganismState,
    pub motors: Motors,
    pub cues: Cues,
    pub senses: Senses,
    pub drives: Drives,
    pub traits: Vec<TraitValue>,
    pub instincts: Vec<LiveInstinct>,
    pub genome: Genome,
}

impl From<&universe::OrganismState> for OrganismState {
    fn from(organism: &universe::OrganismState) -> Self {
        let (life, genome) = (&organism.life, &organism.genome);
        let traits = views::traits(organism).map(|(name, value)| TraitValue {
            name: name.to_owned(),
            value,
        });
        Self {
            body: organism.into(),
            motors: life.motors,
            cues: life.cues,
            senses: life.senses,
            drives: life.drives,
            traits: traits.collect(),
            instincts: views::instincts_of(organism),
            genome: genome.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OrganismDetail {
    pub turn: u64,
    pub organism: OrganismState,
}

impl OrganismDetail {
    pub fn lookup(sim: &Simulation, id: OrganismId) -> Option<Self> {
        let organism = sim.organism(id)?.into();
        let turn = sim.turn();
        Some(Self { turn, organism })
    }
}
