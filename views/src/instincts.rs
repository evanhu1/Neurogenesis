use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use universe::parts::{Action, Sense, Senses};
use universe::{Link, OrganismState};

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
        write!(f, "{}{}", response(to, weight > 0.0), moment(from))
    }
}

fn response(to: Action, more: bool) -> &'static str {
    match (to, more) {
        (Action::WantRed, true) => "seeks red",
        (Action::WantRed, false) => "avoids red",
        (Action::WantGreen, true) => "seeks green",
        (Action::WantGreen, false) => "avoids green",
        (Action::WantBlue, true) => "seeks blue",
        (Action::WantBlue, false) => "avoids blue",
        (Action::WantNear, true) => "approaches its neighbor",
        (Action::WantNear, false) => "shuns its neighbor",
        (Action::Thrust, true) => "speeds up",
        (Action::Thrust, false) => "slows down",
        (Action::Grow, true) => "grows before it divides",
        (Action::Grow, false) => "divides small",
        (Action::Skin, true) => "turns its scent from red to green",
        (Action::Skin, false) => "turns its scent from red to blue",
        (Action::Mouth, true) => "turns its taste from red to green",
        (Action::Mouth, false) => "turns its taste from red to blue",
        (Action::Cell1, true) => "charges cell 1",
        (Action::Cell1, false) => "drains cell 1",
        (Action::Cell2, true) => "charges cell 2",
        (Action::Cell2, false) => "drains cell 2",
        (Action::Cell3, true) => "charges cell 3",
        (Action::Cell3, false) => "drains cell 3",
        (Action::Cell4, true) => "charges cell 4",
        (Action::Cell4, false) => "drains cell 4",
    }
}

fn moment(from: Sense) -> &'static str {
    match from {
        Sense::Prey => " when its neighbor suits its mouth",
        Sense::Danger => " when it suits its neighbor's mouth",
        Sense::Always => "",
        Sense::Cell1 => " when cell 1 is charged",
        Sense::Cell2 => " when cell 2 is charged",
        Sense::Cell3 => " when cell 3 is charged",
        Sense::Cell4 => " when cell 4 is charged",
    }
}

fn strong(o: &OrganismState) -> Vec<Instinct> {
    let mut links: Vec<Link> = Vec::with_capacity(o.genome.links.len());
    for link in &o.genome.links {
        let same = |known: &&mut Link| (known.from, known.to) == (link.from, link.to);
        match links.iter_mut().find(same) {
            Some(known) => known.weight += link.weight,
            None => links.push(*link),
        }
    }
    links.retain(|link| link.weight.abs() >= STRONG);
    links.sort_by(|a, b| b.weight.abs().total_cmp(&a.weight.abs()));
    let force =
        |link: Link, senses: &Senses| senses[link.from as usize].max(0.0) * link.weight.abs();
    let instincts = links.into_iter().map(|link| Instinct {
        link,
        force: force(link, &o.life.senses),
    });
    instincts.collect()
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
