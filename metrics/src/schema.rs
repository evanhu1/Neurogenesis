//! Lifetime feeding counts for completed organisms.
use serde::{Deserialize, Serialize};

/// The origin distinguishes founders from their descendants in population counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum OrganismOrigin {
    /// Part of the population spawned at tick 0.
    InitialFounder = 0,
    /// Born via a successful in-world reproduction event.
    Descendant = 1,
}

impl OrganismOrigin {
    pub const fn code(self) -> u8 {
        self as u8
    }
}

pub const DESCENDANT_CODE: u8 = OrganismOrigin::Descendant.code();

/// One row per organism, emitted at death (or at end-of-run for survivors).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrganismLifetimeRow {
    pub id: u64,
    pub origin: u8,
    /// Absent for founders and organisms already alive at recording start.
    pub birth_tick: Option<u64>,
    pub death_tick: Option<u64>,
    /// Every action taken over the lifetime (includes Idle and Turns).
    pub total_actions: u64,
    /// Lifetime plant (foraging) consumptions.
    pub plant_consumptions: u64,
    /// Lifetime prey/corpse (predation) consumptions.
    pub prey_consumptions: u64,
}
