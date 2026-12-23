use kernel::{
    ItemDrift, ItemId, OrganismFacing, OrganismId, OrganismMove, Orientation,
    RemovedEntityPosition, ReproductionEvent, RgbColor, Universe, Vec3,
};
use serde::{Deserialize, Serialize};
use universe::parts::{
    self, Brain as _, Drives, Environment as _, Genome as _, Organism as _, Signal, Smells,
    Sunlight,
};
use universe::{
    BrainState, Food, FoodKind, Genome, LifecycleGenes, MetricsSnapshot, MotorCommand, MouthAction,
    Neurogenesis, Reproduction, Simulation, TickDelta,
};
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
    pub health: f32,
    pub max_health: f32,
    pub damage_taken_last_turn: f32,
    pub consumptions_count: u64,
    pub plant_consumptions_count: u64,
    pub prey_consumptions_count: u64,
    pub reproductions_count: u64,
    pub color: RgbColor,
    pub diet: f32,
    pub length: f32,
    #[serde(flatten)]
    pub act: Act,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Act {
    pub thrust: f32,
    pub mouth: Option<MouthAction>,
    pub lure: Option<Signal>,
    pub pull: f32,
    pub calling: bool,
}

impl From<&universe::OrganismState> for Act {
    fn from(organism: &universe::OrganismState) -> Self {
        let life = &organism.life;
        let (signal, want) = parts::lure(&life.drives, &life.smells);
        let pull = want * life.smells[signal as usize].pull();
        Self {
            thrust: life.last_motors.thrust,
            mouth: life.last_motors.mouth,
            lure: (pull.abs() > FAINT_PULL).then_some(signal),
            pull,
            calling: organism.presence().call > 0.0,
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
            health: life.health,
            max_health: life.max_health,
            damage_taken_last_turn: life.damage_taken_last_turn,
            consumptions_count: life.consumptions_count(),
            plant_consumptions_count: life.plant_consumptions_count,
            prey_consumptions_count: life.prey_consumptions_count,
            reproductions_count: organism.reproductions_count,
            color: organism.color,
            diet: organism.genome.body().diet,
            length: organism.life.length,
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
    pub universe: String,
    pub width: f32,
    pub organism_radius: f32,
    pub food_radius: f32,
    pub interaction_half_angle_deg: f32,
    pub interaction_reach: f32,
    pub motor_energy_cost: f32,
    pub sunlight: Sunlight,
    pub vents: Vec<Vec3>,
    pub organisms: Vec<WorldOrganismState>,
    pub foods: Vec<FoodState>,
    pub metrics: MetricsSnapshot,
}

impl From<&Simulation> for WorldSnapshotView {
    fn from(sim: &Simulation) -> Self {
        let limits = sim.universe().limits();
        let vents = sim.universe().environment().vents();
        Self {
            turn: sim.turn(),
            rng_seed: sim.seed(),
            universe: Neurogenesis::NAME.to_owned(),
            width: sim.world().width(),
            organism_radius: kernel::ORGANISM_RADIUS,
            food_radius: kernel::ITEM_RADIUS,
            interaction_half_angle_deg: limits.half_angle_deg,
            interaction_reach: limits.reach,
            motor_energy_cost: limits.motor_energy_cost,
            sunlight: sim.universe().sunlight(sim.turn()),
            vents: vents.iter().map(|vent| vent.place).collect(),
            organisms: sim
                .organisms()
                .iter()
                .map(WorldOrganismState::from)
                .collect(),
            foods: sim.items().iter().map(FoodState::from).collect(),
            metrics: sim.metrics().clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Vitals(
    OrganismId,
    f32,
    f32,
    f32,
    u64,
    u64,
    u64,
    f32,
    Option<MouthAction>,
    Option<Signal>,
    f32,
    bool,
);

impl From<&universe::OrganismState> for Vitals {
    fn from(organism: &universe::OrganismState) -> Self {
        let life = &organism.life;
        let act = Act::from(organism);
        Self(
            organism.id,
            organism.energy,
            life.health,
            life.damage_taken_last_turn,
            life.plant_consumptions_count,
            life.prey_consumptions_count,
            organism.reproductions_count,
            act.thrust,
            act.mouth,
            act.lure,
            act.pull,
            act.calling,
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TickDeltaView {
    pub turn: u64,
    pub moves: Vec<OrganismMove>,
    pub vitals: Vec<Vitals>,
    pub facing_updates: Vec<OrganismFacing>,
    pub removed_positions: Vec<RemovedEntityPosition>,
    pub spawned: Vec<WorldOrganismState>,
    pub reproduction_events: Vec<ReproductionEvent>,
    pub food_spawned: Vec<FoodState>,
    pub food_drifts: Vec<ItemDrift>,
    pub food_energies: Vec<f32>,
    pub sunlight: Sunlight,
    pub metrics: MetricsSnapshot,
}

impl TickDeltaView {
    pub fn new(delta: TickDelta, sim: &Simulation) -> Self {
        Self {
            turn: delta.turn,
            moves: delta.moves,
            vitals: sim.organisms().iter().map(Vitals::from).collect(),
            facing_updates: delta.facing_updates,
            removed_positions: delta.removed_positions,
            spawned: sim
                .world()
                .newborns()
                .iter()
                .map(WorldOrganismState::from)
                .collect(),
            reproduction_events: delta.reproduction_events,
            food_spawned: delta.items_added.iter().map(FoodState::from).collect(),
            food_drifts: delta.drifts,
            food_energies: sim.items().iter().map(|food| food.energy).collect(),
            sunlight: sim.universe().sunlight(delta.turn),
            metrics: delta.metrics,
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
    pub last_motors: MotorCommand,
    pub smells: Smells,
    pub drives: Drives,
    pub base_metabolic_cost: f32,
    pub lifecycle: LifecycleGenes,
    pub gut: f32,
    pub stamina: f32,
    pub reserve: f32,
    pub traits: Vec<TraitValue>,
    pub instincts: Vec<LiveInstinct>,
    pub network: Option<BrainState>,
    pub genome: Genome,
}

impl From<&universe::OrganismState> for OrganismState {
    fn from(organism: &universe::OrganismState) -> Self {
        let life = &organism.life;
        let genome = &organism.genome;
        let network = life.brain.network();
        Self {
            body: organism.into(),
            last_motors: life.last_motors,
            smells: life.smells,
            drives: life.drives,
            base_metabolic_cost: life.base_metabolic_cost,
            lifecycle: genome.body().clone(),
            gut: life.gut,
            stamina: life.stamina,
            reserve: <Reproduction as parts::Reproduction>::reserve(organism),
            traits: <Genome as parts::Genome>::TRAITS
                .iter()
                .map(|t| TraitValue {
                    name: t.name.to_owned(),
                    value: (t.read)(genome),
                })
                .collect(),
            instincts: network.map_or_else(Vec::new, views::instincts_of),
            network: network.cloned(),
            genome: genome.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OrganismDetail {
    pub turn: u64,
    pub organism: OrganismState,
    pub reproduction_ready: bool,
}

impl OrganismDetail {
    pub fn lookup(sim: &Simulation, id: OrganismId) -> Option<Self> {
        let organism = sim.organism(id)?;
        Some(Self {
            turn: sim.turn(),
            reproduction_ready: sim.universe().reproduction_ready(sim.world(), organism),
            organism: organism.into(),
        })
    }
}
