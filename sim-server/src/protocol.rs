use kernel::{
    FoodState, MetricsSnapshot, OrganismFacing, OrganismId, OrganismMove, Orientation,
    RemovedEntityPosition, ReproductionEvent, RgbColor, SpeciesId, TickDelta, Universe, Vec3,
};
use serde::{Deserialize, Serialize};
use universe::{BrainState, MotorCommand, Neurogenesis, OrganismGenome, Settings, Simulation};

pub const MAX_FOUNDERS: usize = 32;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ApiError {
    pub code: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorldOrganismState {
    pub id: OrganismId,
    pub species_id: SpeciesId,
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
}

impl From<&universe::OrganismState> for WorldOrganismState {
    fn from(organism: &universe::OrganismState) -> Self {
        let condition = Neurogenesis::condition(organism);
        Self {
            id: organism.id,
            species_id: organism.species_id,
            position: organism.position,
            generation: organism.generation,
            age_turns: organism.age_turns,
            facing: organism.facing,
            energy: organism.energy,
            health: condition.health,
            max_health: condition.max_health,
            damage_taken_last_turn: condition.damage_taken_last_turn,
            consumptions_count: condition.consumptions_count(),
            plant_consumptions_count: condition.plant_consumptions_count,
            prey_consumptions_count: condition.prey_consumptions_count,
            reproductions_count: organism.reproductions_count,
            color: organism.color,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorldSnapshotView {
    pub turn: u64,
    pub rng_seed: u64,
    pub universe: String,
    pub width: f32,
    pub settings: Settings,
    pub organism_radius: f32,
    pub food_radius: f32,
    pub interaction_half_angle_deg: f32,
    pub interaction_reach: f32,
    pub organisms: Vec<WorldOrganismState>,
    pub foods: Vec<FoodState>,
    pub metrics: MetricsSnapshot,
}

impl From<&Simulation> for WorldSnapshotView {
    fn from(sim: &Simulation) -> Self {
        Self {
            turn: sim.turn(),
            rng_seed: sim.seed(),
            universe: Neurogenesis::NAME.to_owned(),
            width: sim.world().width(),
            settings: sim.settings().clone(),
            organism_radius: kernel::ORGANISM_RADIUS,
            food_radius: kernel::FOOD_RADIUS,
            interaction_half_angle_deg: sim.settings().interaction_half_angle_deg(),
            interaction_reach: universe::INTERACTION_REACH,
            organisms: sim
                .organisms()
                .iter()
                .map(WorldOrganismState::from)
                .collect(),
            foods: sim.foods().to_vec(),
            metrics: sim.metrics().clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Vitals(OrganismId, f32, f32, f32, u64, u64, u64);

impl From<&universe::OrganismState> for Vitals {
    fn from(organism: &universe::OrganismState) -> Self {
        let condition = Neurogenesis::condition(organism);
        Self(
            organism.id,
            organism.energy,
            condition.health,
            condition.damage_taken_last_turn,
            condition.plant_consumptions_count,
            condition.prey_consumptions_count,
            organism.reproductions_count,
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
            food_spawned: delta.food_spawned,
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
    Pause,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OrganismState {
    #[serde(flatten)]
    pub body: WorldOrganismState,
    pub last_motors: MotorCommand,
    pub base_metabolic_cost: f32,
    pub brain: BrainState,
    pub genome: OrganismGenome,
}

impl From<&universe::OrganismState> for OrganismState {
    fn from(organism: &universe::OrganismState) -> Self {
        let life = &organism.life;
        Self {
            body: organism.into(),
            last_motors: life.last_motors,
            base_metabolic_cost: life.base_metabolic_cost,
            brain: life.brain.clone(),
            genome: organism.genome.clone(),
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
