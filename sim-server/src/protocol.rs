use serde::{Deserialize, Serialize};
use types::{
    organism_visual, FoodState, MetricsSnapshot, OrganismFacing, OrganismId, OrganismMove,
    OrganismState, Orientation, RemovedEntityPosition, ReproductionEvent, SpeciesId, TerrainBody,
    TickDelta, VisualProperties,
};
use world_sim::Simulation;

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
    pub position: types::Vec3,
    pub vision_distance: u32,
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
    pub visual: VisualProperties,
}

impl From<&OrganismState> for WorldOrganismState {
    fn from(organism: &OrganismState) -> Self {
        Self {
            id: organism.id,
            species_id: organism.species_id,
            position: organism.position,
            vision_distance: organism.genome.topology.vision_distance,
            generation: organism.generation,
            age_turns: organism.age_turns,
            facing: organism.facing,
            energy: organism.energy,
            health: organism.health,
            max_health: organism.max_health,
            damage_taken_last_turn: organism.damage_taken_last_turn,
            consumptions_count: organism.consumptions_count,
            plant_consumptions_count: organism.plant_consumptions_count,
            prey_consumptions_count: organism.prey_consumptions_count,
            reproductions_count: organism.reproductions_count,
            visual: organism_visual(organism.genome.lifecycle.body_color),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorldSnapshotView {
    pub turn: u64,
    pub rng_seed: u64,
    pub config: types::WorldConfig,
    pub organism_radius: f32,
    pub food_radius: f32,
    pub vision_half_angle_deg: f32,
    pub fovea_half_angle_deg: f32,
    pub interaction_half_angle_deg: f32,
    pub interaction_reach: f32,
    pub organisms: Vec<WorldOrganismState>,
    pub foods: Vec<FoodState>,
    pub terrain: Vec<TerrainBody>,
    pub metrics: MetricsSnapshot,
}

impl From<&Simulation> for WorldSnapshotView {
    fn from(sim: &Simulation) -> Self {
        Self {
            turn: sim.turn(),
            rng_seed: sim.seed(),
            config: sim.config().clone(),
            organism_radius: types::ORGANISM_RADIUS,
            food_radius: types::FOOD_RADIUS,
            vision_half_angle_deg: sim.config().vision_half_angle_deg(),
            fovea_half_angle_deg: types::FOVEA_HALF_ANGLE_DEG,
            interaction_half_angle_deg: sim.config().interaction_half_angle_deg(),
            interaction_reach: types::INTERACTION_REACH,
            organisms: sim
                .organisms()
                .iter()
                .map(WorldOrganismState::from)
                .collect(),
            foods: sim.foods().to_vec(),
            terrain: sim.terrain().to_vec(),
            metrics: sim.metrics().clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Vitals(OrganismId, f32, f32, f32, u64, u64, u64);

impl From<&OrganismState> for Vitals {
    fn from(o: &OrganismState) -> Self {
        Self(
            o.id,
            o.energy,
            o.health,
            o.damage_taken_last_turn,
            o.plant_consumptions_count,
            o.prey_consumptions_count,
            o.reproductions_count,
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
            spawned: delta.spawned.iter().map(WorldOrganismState::from).collect(),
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
pub struct OrganismDetail {
    pub turn: u64,
    pub organism: OrganismState,
    pub active_action_neuron_id: Option<types::NeuronId>,
    pub reproduction_ready: bool,
}

impl OrganismDetail {
    pub fn lookup(sim: &Simulation, id: OrganismId) -> Option<Self> {
        let organism = sim.organism(id)?;
        Some(Self {
            turn: sim.turn(),
            active_action_neuron_id: organism.last_action_taken.neuron_id(),
            reproduction_ready: sim.reproduction_ready(organism),
            organism: organism.clone(),
        })
    }
}
