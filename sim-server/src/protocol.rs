//! Wire schema for the thin file-server. A world is a file on disk; these are
//! the client-facing views the server serializes over HTTP + the WebSocket
//! animation stream. Render-shaped organism/food/terrain data only — the
//! CLI-parity research reads (state/scorecard/inspect/brain/…) are produced by
//! `views` and forwarded as raw JSON, so they have no structs here.

use serde::{Deserialize, Serialize};
use types::{
    organism_visual, FoodState, MetricsSnapshot, OrganismFacing, OrganismId, OrganismMove,
    OrganismState, Orientation, RemovedEntityPosition, ReproductionEvent, SpeciesId, TerrainBody,
    TickDelta, VisualProperties,
};
use world_sim::Simulation;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ApiError {
    pub code: String,
    pub message: String,
}

/// Render-shaped organism: position + display-relevant scalar state + the
/// genome-derived visual properties, without the full brain/genome payload.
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

/// Full render snapshot of a world (the canvas feed): every organism, food, and
/// terrain body plus the current metrics. Avoid cloning full genomes and brains.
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
            vision_half_angle_deg: sim.config().vision_fov_deg * 0.5,
            fovea_half_angle_deg: types::FOVEA_HALF_ANGLE_DEG,
            interaction_half_angle_deg: sim.config().interaction_fov_deg * 0.5,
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

/// Packed as an array per organism in live id order. The tuple contains
/// id, energy, health, damage, plants, prey and offspring.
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

/// One tick's incremental change, applied by the client-side renderer to
/// animate between full snapshots.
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

/// Frames pushed over the `/worlds/{name}/stream` WebSocket: an initial full
/// snapshot, then one delta per advanced tick.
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

/// Changing speed and inspecting a living brain operate on the resident
/// simulation. Pause acknowledges persistence before the next file command.
#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
pub enum StreamControl {
    Focus { id: Option<OrganismId> },
    Speed { tps: u32 },
    Pause,
}

/// The full detail of a single organism (brain + genome), for the inspector
/// panel's brain visualization. `active_action_neuron_id` is the action neuron
/// the organism most recently fired.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OrganismDetail {
    pub turn: u64,
    pub organism: OrganismState,
    pub active_action_neuron_id: Option<types::NeuronId>,
    pub reproduction_ready: bool,
}
