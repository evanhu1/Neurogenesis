use kernel::{EntityId, Kind, Richness};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::ops::Range;
use universe::TickDelta;

const ALIVE: u32 = u32::MAX;
pub const STOCK: u64 = 0;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Lives {
    richness: Richness,
    born: Vec<u32>,
    died: Vec<u32>,
    plants: Vec<u32>,
    prey: Vec<u32>,
    traits: Vec<f32>,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct LifeRecord {
    pub id: u64,
    pub parent: Option<u64>,
    pub born: u64,
    pub died: Option<u64>,
    pub offspring: u64,
    pub plants: u64,
    pub prey: u64,
}

impl Lives {
    pub fn new(founders: usize) -> Self {
        Self {
            richness: Richness::new(founders),
            ..Self::default()
        }
    }

    pub fn count(&self) -> u64 {
        self.born.len() as u64
    }

    pub fn birth(&mut self, turn: u64, traits: impl Iterator<Item = f64>) {
        self.born.push(turn as u32);
        self.died.push(ALIVE);
        self.plants.push(0);
        self.prey.push(0);
        self.traits.extend(traits.map(|value| value as f32));
    }

    pub fn observe(&mut self, delta: &TickDelta) {
        self.richness.observe(delta);
        for removed in &delta.removed_positions {
            if let EntityId::Organism(id) = removed.entity_id {
                self.died[id.0 as usize] = delta.turn as u32;
            }
        }
    }

    pub fn ate(&mut self, id: u64, plants: u64, prey: u64) {
        self.plants[id as usize] = plants as u32;
        self.prey[id as usize] = prey as u32;
    }

    pub fn traits(&self, id: u64) -> &[f32] {
        let width = self.traits.len() / self.born.len();
        &self.traits[id as usize * width..][..width]
    }

    pub fn get(&self, id: u64) -> Option<LifeRecord> {
        let index = id as usize;
        let born = *self.born.get(index)?;
        let died = self.died[index];
        Some(LifeRecord {
            id,
            parent: self.richness.parent(id),
            born: born.into(),
            died: (died != ALIVE).then_some(died.into()),
            offspring: self.richness.births(id),
            plants: self.plants[index].into(),
            prey: self.prey[index].into(),
        })
    }

    pub fn iter(&self) -> impl Iterator<Item = LifeRecord> + '_ {
        (0..self.count()).filter_map(|id| self.get(id))
    }

    pub fn ancestors(&self, id: u64) -> Vec<u64> {
        std::iter::successors(Some(id), |&id| self.richness.parent(id)).collect()
    }

    pub fn kinds(&self, living: impl Iterator<Item = u64>) -> Kinds {
        let mut found = self.richness.new_kinds(living);
        found.sort_unstable_by_key(|kind| kind.founder);
        let founders: BTreeMap<_, _> = found.iter().map(|kind| (kind.founder, ())).collect();
        let mut of = Vec::with_capacity(self.born.len());
        for id in 0..self.count() {
            of.push(match self.richness.parent(id) {
                _ if founders.contains_key(&id) => id,
                Some(parent) => of[parent as usize],
                None => STOCK,
            });
        }
        Kinds { found, of }
    }
}

#[derive(Debug, Clone)]
pub struct Kinds {
    pub found: Vec<Kind>,
    of: Vec<u64>,
}

impl Kinds {
    pub fn of(&self, id: u64) -> u64 {
        self.of[id as usize]
    }
}

pub fn lived_during(life: &LifeRecord, turns: &Range<u64>) -> u64 {
    let end = life.died.unwrap_or(u64::MAX).min(turns.end);
    end.saturating_sub(life.born.max(turns.start))
}
