use crate::{EntityId, TickDelta};
use serde::{Deserialize, Serialize};

const LUCK_MARGIN: f64 = 3.0;

type LifeRow = (Option<u32>, bool, f64, f64);

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(from = "LifeRow", into = "LifeRow")]
struct Life {
    parent: Option<u32>,
    novel: bool,
    births: f64,
    expected: f64,
}

impl From<LifeRow> for Life {
    fn from((parent, novel, births, expected): LifeRow) -> Self {
        Self {
            parent,
            novel,
            births,
            expected,
        }
    }
}

impl From<Life> for LifeRow {
    fn from(life: Life) -> Self {
        (life.parent, life.novel, life.births, life.expected)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Richness {
    lives: Vec<Life>,
    births_per_head: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Kind {
    pub founder: u64,
    pub births: u64,
    pub expected_births: f64,
}

impl Richness {
    pub fn new(founders: usize) -> Self {
        let founder = Life {
            parent: None,
            novel: false,
            births: 0.0,
            expected: 0.0,
        };
        Self {
            lives: vec![founder; founders],
            births_per_head: 0.0,
        }
    }

    pub fn parent(&self, id: u64) -> Option<u64> {
        self.lives[id as usize].parent.map(u64::from)
    }

    pub fn births(&self, id: u64) -> u64 {
        self.lives[id as usize].births as u64
    }

    pub fn observe<K, M>(&mut self, delta: &TickDelta<K, M>) {
        let births = &delta.reproduction_events;
        let deaths = || {
            delta.removed_positions.iter().filter_map(|removed| {
                let EntityId::Organism(id) = removed.entity_id else {
                    return None;
                };
                Some(id.0 as usize)
            })
        };
        let parents = delta.population + deaths().count() - births.len();
        if parents > 0 {
            self.births_per_head += births.len() as f64 / parents as f64;
        }
        for id in deaths() {
            self.lives[id].expected += self.births_per_head;
        }
        for event in births {
            debug_assert_eq!(event.child_id.0 as usize, self.lives.len());
            self.lives[event.parent_id.0 as usize].births += 1.0;
            self.lives.push(Life {
                parent: Some(event.parent_id.0 as u32),
                novel: false,
                births: 0.0,
                expected: -self.births_per_head,
            });
        }
        for id in &delta.novel_births {
            self.lives[id.0 as usize].novel = true;
        }
    }

    pub fn new_kinds(&self, living: impl Iterator<Item = u64>) -> Vec<Kind> {
        let mut lives = self.lives.clone();
        for id in living {
            lives[id as usize].expected += self.births_per_head;
        }
        let head_starts = head_starts(&lives);
        let luck = (lives.len() as f64).ln() + LUCK_MARGIN;
        let mut kinds = Vec::new();
        for id in (0..lives.len()).rev() {
            let life = lives[id];
            let Some(parent) = life.parent else { continue };
            let expected = life.expected * head_starts[id];
            if life.novel && evidence(life.births, expected) > luck {
                kinds.push(Kind {
                    founder: id as u64,
                    births: life.births as u64,
                    expected_births: expected,
                });
            } else {
                let parent = &mut lives[parent as usize];
                parent.births += life.births;
                parent.expected += life.expected;
            }
        }
        kinds
    }
}

fn evidence(births: f64, expected: f64) -> f64 {
    if births <= expected {
        return 0.0;
    }
    births * (births / expected).ln() - (births - expected)
}

fn head_starts(lives: &[Life]) -> Vec<f64> {
    let mut roots = Vec::with_capacity(lives.len());
    let mut lineages = vec![(0.0, 0.0); lives.len()];
    for (id, life) in lives.iter().enumerate() {
        let root = life.parent.map_or(id, |parent| roots[parent as usize]);
        roots.push(root);
        lineages[root].0 += life.births;
        lineages[root].1 += life.expected;
    }
    let head_start = |root: usize| {
        let (births, expected) = lineages[root];
        if births > expected {
            births / expected
        } else {
            1.0
        }
    };
    roots.into_iter().map(head_start).collect()
}
