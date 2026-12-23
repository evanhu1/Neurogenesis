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
id_newtype!(ItemId, u64);

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(tag = "entity_type", content = "id")]
pub enum EntityId {
    Organism(OrganismId),
    Item(ItemId),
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

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Item<K> {
    pub id: ItemId,
    pub position: Vec3,
    pub energy: f32,
    pub kind: K,
    pub color: RgbColor,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct ReproductionEvent {
    pub parent_id: OrganismId,
    pub parent_age_turns: u64,
    pub parent_generation: u64,
    pub investment_energy: f32,
    pub parent_energy_after_event: f32,
    pub child_id: OrganismId,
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
pub struct ItemDrift {
    pub id: ItemId,
    pub to: Vec3,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct RemovedEntityPosition {
    pub entity_id: EntityId,
    pub position: Vec3,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Changes {
    pub moves: Vec<OrganismMove>,
    pub facing_updates: Vec<OrganismFacing>,
    pub removed_positions: Vec<RemovedEntityPosition>,
    pub reproduction_events: Vec<ReproductionEvent>,
    pub novel_births: Vec<OrganismId>,
    pub drifts: Vec<ItemDrift>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TickDelta<K, M> {
    pub turn: u64,
    pub population: usize,
    pub moves: Vec<OrganismMove>,
    pub facing_updates: Vec<OrganismFacing>,
    pub removed_positions: Vec<RemovedEntityPosition>,
    pub reproduction_events: Vec<ReproductionEvent>,
    pub novel_births: Vec<OrganismId>,
    pub drifts: Vec<ItemDrift>,
    pub items_added: Vec<Item<K>>,
    pub metrics: M,
}
