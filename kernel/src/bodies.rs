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

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReproductionEvent {
    pub parent_id: OrganismId,
    pub parent_age_turns: u64,
    pub parent_generation: u64,
    pub child_id: OrganismId,
    pub birthplace: Vec3,
    pub novel: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrganismMove {
    pub id: OrganismId,
    pub from: Vec3,
    pub to: Vec3,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TickDelta<G, L, K> {
    pub turn: u64,
    pub moves: Vec<OrganismMove>,
    pub deaths: Vec<Organism<G, L>>,
    pub reproduction_events: Vec<ReproductionEvent>,
    pub items_removed: Vec<ItemId>,
    pub items_added: Vec<Item<K>>,
}
