use crate::{IVec3, TickDelta, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

const ERA: u64 = 100;
const NEIGHBORHOOD: f32 = 12.0;
const CAUTION: f64 = 4.0;
const LUCK_MARGIN: f64 = 5.0;

type Home = (u64, IVec3);

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Life {
    parent: Option<u32>,
    novel: bool,
    births: u32,
    home: Home,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Richness {
    lives: Vec<Life>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Kind {
    pub founder: u64,
    pub births: u64,
    pub expected_births: f64,
}

#[derive(Debug, Clone, Copy, Default)]
struct Tally {
    births: f64,
    lives: f64,
}

impl Tally {
    fn add(&mut self, births: f64, lives: f64) {
        self.births += births;
        self.lives += lives;
    }

    fn mean(self) -> f64 {
        self.births / self.lives
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct Line {
    births: f64,
    expected: f64,
}

impl Line {
    fn grow(&mut self, by: Line) {
        self.births += by.births;
        self.expected += by.expected;
    }

    fn evidence(self, spread: f64) -> f64 {
        let Self { births, expected } = self;
        if births <= expected {
            return 0.0;
        }
        let slack = expected / (spread - 1.0).max(1e-6);
        let surprise = ((births - expected) / (expected + slack)).ln_1p();
        births * (births / expected).ln() - (births + slack) * surprise
    }
}

impl Richness {
    pub fn new(founders: impl Iterator<Item = Vec3>) -> Self {
        let founder = |place| Life {
            parent: None,
            novel: false,
            births: 0,
            home: home(0, place),
        };
        Self {
            lives: founders.map(founder).collect(),
        }
    }

    pub fn parent(&self, id: u64) -> Option<u64> {
        self.lives[id as usize].parent.map(u64::from)
    }

    pub fn births(&self, id: u64) -> u64 {
        self.lives[id as usize].births.into()
    }

    pub fn observe<G, L, K>(&mut self, delta: &TickDelta<G, L, K>) {
        for event in &delta.reproduction_events {
            debug_assert_eq!(event.child_id.0 as usize, self.lives.len());
            self.lives[event.parent_id.0 as usize].births += 1;
            self.lives.push(Life {
                parent: Some(event.parent_id.0 as u32),
                novel: event.novel,
                births: 0,
                home: home(delta.turn, event.birthplace),
            });
        }
    }

    pub fn new_kinds(&self) -> Vec<Kind> {
        let luck = (self.lives.len() as f64).ln() + LUCK_MARGIN;
        let mut family = vec![0_u32; self.lives.len()];
        let mut families = vec![(0..self.lives.len()).collect::<Vec<_>>()];
        let mut splits = 0;
        let mut kinds = Vec::new();
        while let Some(members) = families.pop() {
            let Some(kind) = self.clearest_line(&members, &family, luck) else {
                continue;
            };
            let founder = kind.founder as usize;
            if self.lives[founder].novel {
                kinds.push(kind);
            }
            splits += 1;
            family[founder] = splits;
            let (line, rest) = members.into_iter().partition(|&id| {
                if let Some(parent) = self.lives[id].parent {
                    if family[parent as usize] == splits {
                        family[id] = splits;
                    }
                }
                family[id] == splits
            });
            families.extend([line, rest]);
        }
        kinds
    }

    fn clearest_line(&self, members: &[usize], family: &[u32], luck: f64) -> Option<Kind> {
        let births = |id: usize| f64::from(self.lives[id].births);
        let mut eras: HashMap<u64, Tally> = HashMap::new();
        let mut homes: HashMap<Home, Tally> = HashMap::new();
        for &id in members {
            let home = self.lives[id].home;
            eras.entry(home.0).or_default().add(births(id), 1.0);
            homes.entry(home).or_default().add(births(id), 1.0);
        }
        let expected = |id: usize| {
            let home = self.lives[id].home;
            let mut near = homes[&home];
            near.add(CAUTION * eras[&home.0].mean(), CAUTION);
            near.mean()
        };
        let mut spread = Tally::default();
        for &id in members {
            let expected = expected(id);
            spread.add((births(id) - expected).powi(2), expected);
        }

        let mut lines: HashMap<usize, Line> = HashMap::new();
        let mut clearest = (luck, None);
        for era in members.chunk_by(|&a, &b| self.lives[a].home.0 == self.lives[b].home.0) {
            let own = |&id: &usize| {
                let (births, expected) = (births(id), expected(id));
                (id, Line { births, expected })
            };
            let mut growing: BTreeMap<usize, Line> = era.iter().map(own).collect();
            while let Some((id, growth)) = growing.pop_last() {
                let line = lines.entry(id).or_default();
                line.grow(growth);
                let evidence = line.evidence(spread.mean());
                if evidence > clearest.0 && id != members[0] {
                    clearest = (evidence, Some((id, *line)));
                }
                if let Some(parent) = self.lives[id].parent {
                    if family[parent as usize] == family[id] {
                        growing.entry(parent as usize).or_default().grow(growth);
                    }
                }
            }
        }
        clearest.1.map(|(founder, line)| Kind {
            founder: founder as u64,
            births: line.births as u64,
            expected_births: line.expected,
        })
    }
}

fn home(turn: u64, place: Vec3) -> Home {
    (turn / ERA, (place / NEIGHBORHOOD).floor().as_ivec3())
}
