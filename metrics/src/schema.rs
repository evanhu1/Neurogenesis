use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum OrganismOrigin {
    InitialFounder = 0,
    Descendant = 1,
}

impl OrganismOrigin {
    pub const fn code(self) -> u8 {
        self as u8
    }
}

pub const DESCENDANT_CODE: u8 = OrganismOrigin::Descendant.code();

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrganismLifetimeRow {
    pub id: u64,
    pub origin: u8,
    pub birth_tick: Option<u64>,
    pub death_tick: Option<u64>,
    pub total_actions: u64,
    pub plant_consumptions: u64,
    pub prey_consumptions: u64,
}
