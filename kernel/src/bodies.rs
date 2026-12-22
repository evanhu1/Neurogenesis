use crate::{Orientation, Vec3};
use serde::{Deserialize, Serialize};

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
id_newtype!(FoodId, u64);

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(tag = "entity_type", content = "id")]
pub enum EntityId {
    Organism(OrganismId),
    Food(FoodId),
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

    pub fn hue(self) -> f32 {
        let two_r_minus_g_minus_b = 2.0 * self.r - self.g - self.b;
        let sqrt3_g_minus_b = 3.0_f32.sqrt() * (self.g - self.b);
        if two_r_minus_g_minus_b == 0.0 && sqrt3_g_minus_b == 0.0 {
            return 0.0;
        }
        sqrt3_g_minus_b.atan2(two_r_minus_g_minus_b)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Organism<G, L> {
    pub id: OrganismId,
    pub species_id: SpeciesId,
    pub position: Vec3,
    pub generation: u64,
    pub age_turns: u64,
    pub facing: Orientation,
    pub energy: f32,
    pub reproductions_count: u64,
    pub color: RgbColor,
    pub genome: G,
    pub life: L,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Default)]
pub struct Condition {
    pub health: f32,
    pub max_health: f32,
    pub damage_taken_last_turn: f32,
    pub plant_consumptions_count: u64,
    pub prey_consumptions_count: u64,
}

impl Condition {
    pub fn consumptions_count(&self) -> u64 {
        self.plant_consumptions_count + self.prey_consumptions_count
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum FoodKind {
    Plant,
    Corpse,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FoodState {
    pub id: FoodId,
    pub position: Vec3,
    pub energy: f32,
    pub kind: FoodKind,
    pub color: RgbColor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Death {
    Starvation,
    Age,
    Predation,
    Other,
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

#[derive(Debug, Clone, PartialEq, Default)]
pub struct TickDelta {
    pub turn: u64,
    pub moves: Vec<OrganismMove>,
    pub facing_updates: Vec<OrganismFacing>,
    pub removed_positions: Vec<RemovedEntityPosition>,
    pub reproduction_events: Vec<ReproductionEvent>,
    pub novel_births: Vec<OrganismId>,
    pub food_spawned: Vec<FoodState>,
    pub metrics: MetricsSnapshot,
}
