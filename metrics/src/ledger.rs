//! Per-organism lifetime facts. Only living organisms occupy ledger entries.

use crate::schema::{OrganismLifetimeRow, OrganismOrigin};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use types::{ActionRecord, OrganismId, ReproductionEvent};

/// Identity hasher for integer-keyed HashMaps. OrganismId values are unique
/// monotonic u64s, so the identity function is a perfect hash.
#[derive(Default)]
struct IdHasher(u64);

impl Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _bytes: &[u8]) {
        unreachable!("IdHasher only supports write_u64");
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
}

type IdHashMap<K, V> = HashMap<K, V, BuildHasherDefault<IdHasher>>;

#[derive(Debug, Serialize, Deserialize)]
pub struct OrganismEntry {
    pub id: u64,
    origin: OrganismOrigin,
    born_at: Option<u64>,
    pub num_offspring: u32,
    total_actions: u64,
    plant_consumptions: u64,
    prey_consumptions: u64,
    /// Exclude meals taken before a partial recording started.
    starting_plants: u64,
    starting_prey: u64,
}

impl OrganismEntry {
    fn new(id: u64, origin: OrganismOrigin) -> Self {
        Self {
            id,
            origin,
            born_at: None,
            num_offspring: 0,
            total_actions: 0,
            plant_consumptions: 0,
            prey_consumptions: 0,
            starting_plants: 0,
            starting_prey: 0,
        }
    }

    fn into_lifetime_row(self, death_tick: Option<u64>) -> OrganismLifetimeRow {
        OrganismLifetimeRow {
            id: self.id,
            origin: self.origin.code(),
            birth_tick: self.born_at,
            death_tick,
            total_actions: self.total_actions,
            plant_consumptions: self.plant_consumptions.saturating_sub(self.starting_plants),
            prey_consumptions: self.prey_consumptions.saturating_sub(self.starting_prey),
        }
    }
}

// Hash table insertion order can change after a save and reload.
fn serialize_by_id<S: serde::Serializer>(
    map: &IdHashMap<OrganismId, OrganismEntry>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    let mut rows: Vec<_> = map.iter().collect();
    rows.sort_unstable_by_key(|(id, _)| id.0);
    serializer.collect_map(rows)
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Ledger {
    #[serde(serialize_with = "serialize_by_id")]
    sidecar: IdHashMap<OrganismId, OrganismEntry>,
    descendant_population: u32,
    births: u64,
    total_parent_age: u64,
}

impl Ledger {
    pub fn new() -> Self {
        Self {
            sidecar: IdHashMap::default(),
            descendant_population: 0,
            births: 0,
            total_parent_age: 0,
        }
    }

    /// The same origin rule applies to a fresh world, a birth and a live
    /// organism encountered when recording starts partway through a run.
    pub fn birth(&mut self, id: OrganismId, generation: u64) -> &mut OrganismEntry {
        let origin = if generation > 0 {
            OrganismOrigin::Descendant
        } else {
            OrganismOrigin::InitialFounder
        };
        if origin == OrganismOrigin::Descendant {
            self.descendant_population = self.descendant_population.saturating_add(1);
        }
        self.sidecar
            .entry(id)
            .or_insert_with(|| OrganismEntry::new(id.0, origin))
    }

    pub(crate) fn record_newborn(&mut self, organism: &types::OrganismState, tick: u64) {
        self.birth(organism.id, organism.generation).born_at = Some(tick);
    }

    pub fn register_existing(&mut self, organism: &types::OrganismState) {
        let entry = self.birth(organism.id, organism.generation);
        entry.starting_plants = organism.plant_consumptions_count;
        entry.starting_prey = organism.prey_consumptions_count;
    }

    /// Ingest one tick's worth of one organism's action record.
    pub fn record_action(&mut self, record: &ActionRecord) {
        // Absent sidecar entry means we never saw this organism's birth — skip.
        let Some(entry) = self.sidecar.get_mut(&record.organism_id) else {
            return;
        };

        entry.total_actions = entry.total_actions.saturating_add(1);
        entry.plant_consumptions = record.plant_consumptions_count;
        entry.prey_consumptions = record.prey_consumptions_count;
    }

    pub fn record_reproduction(&mut self, event: &ReproductionEvent) {
        self.births += 1;
        self.total_parent_age += event.parent_age_turns;
        if let Some(entry) = self.sidecar.get_mut(&event.parent_id) {
            entry.num_offspring = entry.num_offspring.saturating_add(1);
        }
    }

    pub fn death(&mut self, id: OrganismId, tick: u64) -> Option<OrganismLifetimeRow> {
        let entry = self.sidecar.remove(&id)?;
        if entry.origin == OrganismOrigin::Descendant {
            debug_assert!(
                self.descendant_population > 0,
                "descendant_population underflow: death of {id:?} with zero running count"
            );
            self.descendant_population = self.descendant_population.saturating_sub(1);
        }
        Some(entry.into_lifetime_row(Some(tick)))
    }

    /// Drain remaining live entries at run end. Called once after the last
    /// tick completes so every organism contributes a lifetime row.
    pub fn drain_survivors(&mut self) -> Vec<OrganismLifetimeRow> {
        let survivors = std::mem::take(&mut self.sidecar);
        self.descendant_population = 0;
        survivors
            .into_values()
            .map(|entry| entry.into_lifetime_row(None))
            .collect()
    }

    /// Mean parent age at successful delivery during the recorded span.
    pub fn generation_time(&self) -> Option<f64> {
        (self.births > 0).then(|| self.total_parent_age as f64 / self.births as f64)
    }

    pub fn descendant_population(&self) -> u32 {
        self.descendant_population
    }

    /// Select the living organism with the most offspring. Ties are broken by
    /// lowest id to keep snapshot selection deterministic. Returns `None` when
    /// no living organism has reproduced yet.
    pub fn top_reproducer(&self) -> Option<&OrganismEntry> {
        let mut best: Option<&OrganismEntry> = None;
        for entry in self.sidecar.values() {
            if entry.num_offspring == 0 {
                continue;
            }
            match best {
                None => best = Some(entry),
                Some(current)
                    if entry.num_offspring > current.num_offspring
                        || (entry.num_offspring == current.num_offspring
                            && entry.id < current.id) =>
                {
                    best = Some(entry)
                }
                _ => {}
            }
        }
        best
    }
}

impl Default for Ledger {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use types::{ActionType, OrganismId, VisionSector};

    fn record(action: ActionType, failed: bool, age: u64) -> ActionRecord {
        ActionRecord {
            organism_id: OrganismId(1),
            selected_action: action,
            action_failed: failed,
            reproduction_available: false,
            prey_in_reach: false,
            meal: None,
            food_visible: [false; VisionSector::COUNT],
            age_turns: age,
            utilization: 0.0,
            consumptions_count: 0,
            plant_consumptions_count: 0,
            prey_consumptions_count: 0,
        }
    }

    #[test]
    fn lifetime_row_counts_actions_and_consumptions() {
        let mut ledger = Ledger::new();
        ledger.birth(OrganismId(1), 0);
        ledger.record_action(&record(ActionType::TurnLeft, true, 0));
        ledger.record_action(&record(ActionType::Eat, true, 0));
        let mut ate = record(ActionType::Eat, false, 1);
        ate.plant_consumptions_count = 1;
        ledger.record_action(&ate);

        let row = ledger.death(OrganismId(1), 10).unwrap();
        assert_eq!(row.total_actions, 3);
        assert_eq!(row.plant_consumptions, 1);
    }

    #[test]
    fn top_reproducer_picks_max_offspring_breaking_ties_low_id() {
        let mut ledger = Ledger::new();
        ledger.birth(OrganismId(1), 0);
        ledger.birth(OrganismId(2), 0);
        ledger.birth(OrganismId(3), 0);
        ledger
            .sidecar
            .get_mut(&OrganismId(1))
            .unwrap()
            .num_offspring = 3;
        ledger
            .sidecar
            .get_mut(&OrganismId(2))
            .unwrap()
            .num_offspring = 5;
        ledger
            .sidecar
            .get_mut(&OrganismId(3))
            .unwrap()
            .num_offspring = 5;
        assert_eq!(ledger.top_reproducer().unwrap().id, 2);
    }
}
