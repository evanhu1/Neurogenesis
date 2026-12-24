use crate::schema::{OrganismLifetimeRow, OrganismOrigin};
use kernel::{OrganismId, ReproductionEvent};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use universe::parts::Meals;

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
    pub(crate) meals: Meals,
}

impl OrganismEntry {
    fn new(id: u64, origin: OrganismOrigin) -> Self {
        Self {
            id,
            origin,
            born_at: None,
            num_offspring: 0,
            total_actions: 0,
            meals: Meals::default(),
        }
    }

    fn into_lifetime_row(self, death_tick: Option<u64>) -> OrganismLifetimeRow {
        OrganismLifetimeRow {
            id: self.id,
            origin: self.origin.code(),
            birth_tick: self.born_at,
            death_tick,
            total_actions: self.total_actions,
            meals: self.meals,
        }
    }
}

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

    pub fn record_action(&mut self, id: OrganismId, meals: Meals) -> Meals {
        let Some(entry) = self.sidecar.get_mut(&id) else {
            return Meals::default();
        };
        entry.total_actions += 1;
        let before = std::mem::replace(&mut entry.meals, meals);
        Meals {
            plankton: meals.plankton - before.plankton,
            remains: meals.remains - before.remains,
            prey: meals.prey - before.prey,
        }
    }

    pub fn record_reproduction(&mut self, event: &ReproductionEvent, tick: u64) {
        self.births += 1;
        self.total_parent_age += event.parent_age_turns;
        if let Some(entry) = self.sidecar.get_mut(&event.parent_id) {
            entry.num_offspring = entry.num_offspring.saturating_add(1);
        }
        self.birth(event.child_id, event.parent_generation + 1)
            .born_at = Some(tick);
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

    pub fn generation_time(&self) -> Option<f64> {
        (self.births > 0).then(|| self.total_parent_age as f64 / self.births as f64)
    }

    pub fn descendant_population(&self) -> u32 {
        self.descendant_population
    }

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

    #[test]
    fn lifetime_row_counts_actions_and_consumptions() {
        let mut ledger = Ledger::new();
        ledger.birth(OrganismId(1), 0);
        let plankton = |plankton| Meals {
            plankton,
            ..Meals::default()
        };
        ledger.record_action(OrganismId(1), plankton(0));
        ledger.record_action(OrganismId(1), plankton(0));
        ledger.record_action(OrganismId(1), plankton(1));

        let row = ledger.death(OrganismId(1), 10).unwrap();
        assert_eq!(row.total_actions, 3);
        assert_eq!(row.meals.plankton, 1);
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
