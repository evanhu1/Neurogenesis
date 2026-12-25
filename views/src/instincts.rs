use crate::genes::{links, Link};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use universe::OrganismState;

const STRONG: f32 = 0.3;
const COMMON: f64 = 0.2;

#[derive(Clone, Copy)]
struct Instinct {
    link: Link,
    force: f32,
}

impl fmt::Display for Instinct {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Link { from, to, weight } = self.link;
        let (response, moment) = (response(&name(to), weight > 0.0), moment(&name(from)));
        write!(f, "{response} when {moment}")
    }
}

fn name(part: impl fmt::Debug) -> String {
    format!("{part:?}").replace("Cell", "cell ")
}

fn response(to: &str, more: bool) -> String {
    let says = match (to, more) {
        ("WantPrey", true) => "chases prey",
        ("WantPrey", false) => "shuns prey",
        ("WantScent", true) => "follows the scent it knows",
        ("WantScent", false) => "flees the scent it knows",
        ("Thrust", true) => "speeds up",
        ("Thrust", false) => "slows down",
        (cell, true) => return format!("charges {cell}"),
        (cell, false) => return format!("drains {cell}"),
    };
    says.to_string()
}

fn moment(from: &str) -> String {
    match from {
        "Prey" => "prey is near".to_string(),
        "Scent" => "the scent it knows is near".to_string(),
        cell => format!("{cell} is charged"),
    }
}

fn strong(o: &OrganismState) -> Vec<Instinct> {
    let links = links(&o.genome).filter(|link| link.weight.abs() >= STRONG);
    let mut instincts: Vec<_> = links
        .map(|link| Instinct {
            link,
            force: o.life.senses[link.from as usize].max(0.0) * link.weight.abs(),
        })
        .collect();
    instincts.sort_by(|a, b| b.link.weight.abs().total_cmp(&a.link.weight.abs()));
    instincts
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LiveInstinct {
    pub says: String,
    pub force: f32,
}

pub fn instincts_of(organism: &OrganismState) -> Vec<LiveInstinct> {
    let live = strong(organism).into_iter().map(|instinct| LiveInstinct {
        says: instinct.to_string(),
        force: instinct.force.min(1.0),
    });
    live.collect()
}

#[derive(Serialize)]
pub(super) struct SharedInstinct {
    pub says: String,
    pub share: f64,
    pub weight: f64,
}

pub(super) fn shared(living: &[&OrganismState]) -> Vec<SharedInstinct> {
    let mut found: BTreeMap<_, (Instinct, usize, f64)> = BTreeMap::new();
    for instinct in living.iter().flat_map(|o| strong(o)) {
        let Link { from, to, weight } = instinct.link;
        let key = (from as usize, to as usize, weight > 0.0);
        let (_, holders, total) = found.entry(key).or_insert((instinct, 0, 0.0));
        *holders += 1;
        *total += f64::from(weight);
    }
    let shared = found.into_values().map(|(instinct, holders, total)| {
        let holders = holders as f64;
        SharedInstinct {
            says: instinct.to_string(),
            share: holders / living.len() as f64,
            weight: total / holders,
        }
    });
    let mut common: Vec<_> = shared.filter(|instinct| instinct.share >= COMMON).collect();
    common.sort_by(|a, b| b.share.total_cmp(&a.share));
    common
}
