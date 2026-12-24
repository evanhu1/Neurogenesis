use crate::diet::Diet;
use crate::instincts::{shared, SharedInstinct};
use crate::output::{num, write_json};
use crate::selection::select;
use crate::ReadCtx;
use anyhow::Result;
use kernel::OrganismId;
use serde::Serialize;
use std::fmt;
use std::io::Write;
use universe::{fit, hue, OrganismState};

const SAMPLE: usize = 400;
const RARE: usize = 100;
const FEWEST: usize = 5;
const ALIKE: f32 = 0.5;

#[derive(Serialize)]
struct SpeciesView {
    turn: u64,
    living: usize,
    species: Vec<Species>,
}

#[derive(Serialize)]
struct Species {
    typical: OrganismId,
    living: usize,
    scent: f32,
    mouth: f32,
    energy: f64,
    diet: Diet,
    prey: Vec<OrganismId>,
    instincts: Vec<SharedInstinct>,
}

impl Species {
    fn of(typical: &OrganismState, members: &[&OrganismState], others: &[&OrganismState]) -> Self {
        let sum = |read: fn(&OrganismState) -> f64| members.iter().map(|o| read(o)).sum::<f64>();
        let mut diet = Diet::default();
        for member in members {
            diet.add(member.life.meals);
        }
        let motors = &typical.life.motors;
        let prey = others
            .iter()
            .filter(|other| fit(motors.mouth, other.color) > ALIKE);
        Self {
            typical: typical.id,
            living: members.len(),
            scent: motors.skin,
            mouth: motors.mouth,
            energy: sum(|o| o.energy.into()) / members.len() as f64,
            diet: diet.per_100(sum(|o| o.age_turns as f64)),
            prey: prey.map(|other| other.id).collect(),
            instincts: shared(members),
        }
    }
}

pub(super) fn degrees(angle: f32) -> f32 {
    angle.to_degrees().rem_euclid(360.0)
}

impl fmt::Display for Species {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [plankton, remains, prey] = self.diet.cells();
        writeln!(
            f,
            "{} {}, {} living: scent {:.0}°, mouth {:.0}°, energy {}. In 100 turns it bites plankton {plankton} times, remains {remains} times and prey {prey} times",
            self.diet.living(),
            self.typical.0,
            self.living,
            degrees(self.scent),
            degrees(self.mouth),
            num(self.energy),
        )?;
        let prey = self.prey.iter().map(|id| id.0.to_string());
        let prey: Vec<_> = prey.collect();
        if !prey.is_empty() {
            writeln!(f, "  its mouth fits {}", prey.join(", "))?;
        }
        for instinct in &self.instincts {
            let (percent, weight) = (100.0 * instinct.share, num(instinct.weight));
            writeln!(f, "  {percent:>3.0}%  {} ({weight})", instinct.says)?;
        }
        Ok(())
    }
}

fn alike(one: &OrganismState, other: &OrganismState) -> bool {
    let (mine, its) = (&one.life.motors, &other.life.motors);
    fit(mine.skin, other.color) > ALIKE && fit(mine.mouth, hue(its.mouth)) > ALIKE
}

fn split(mut living: Vec<&OrganismState>) -> Vec<(&OrganismState, Vec<&OrganismState>)> {
    let fewest = (living.len() / RARE).max(FEWEST);
    let mut species = Vec::new();
    while !living.is_empty() {
        let sample = living.iter().step_by(living.len().div_ceil(SAMPLE));
        let like = |one: &OrganismState| sample.clone().filter(|other| alike(one, other)).count();
        let Some(&typical) = sample.clone().max_by_key(|one| like(one)) else {
            break;
        };
        let (members, others): (Vec<_>, _) = living.into_iter().partition(|o| alike(typical, o));
        living = others;
        if members.len() < fewest {
            break;
        }
        species.push((typical, members));
    }
    species.sort_by_key(|(_, members)| std::cmp::Reverse(members.len()));
    species
}

pub fn species(ctx: &ReadCtx, expression: Option<&str>, out: &mut impl Write) -> Result<()> {
    let living = select(ctx, expression)?;
    let count = living.len();
    let found = split(living);
    let typical: Vec<_> = found.iter().map(|(typical, _)| *typical).collect();
    let view = SpeciesView {
        turn: ctx.sim.turn(),
        living: count,
        species: found
            .iter()
            .map(|(one, members)| Species::of(one, members, &typical))
            .collect(),
    };
    if ctx.format.is_json() {
        return write_json(out, view);
    }
    for species in &view.species {
        write!(out, "{species}")?;
    }
    Ok(())
}
