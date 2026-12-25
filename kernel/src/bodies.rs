use crate::Vec3;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct OrganismId(pub u64);

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Organism<G, L> {
    pub id: OrganismId,
    pub position: Vec3,
    pub generation: u64,
    pub age_turns: u64,
    pub facing: Vec3,
    pub energy: f32,
    pub reproductions_count: u64,
    pub genome: G,
    pub life: L,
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
pub struct TickDelta<G, L> {
    pub turn: u64,
    pub moves: Vec<OrganismMove>,
    pub deaths: Vec<Organism<G, L>>,
    pub reproduction_events: Vec<ReproductionEvent>,
}
