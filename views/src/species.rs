use crate::instincts::{shared, SharedInstinct};
use crate::output::{num, write_json};
use crate::selection::select;
use crate::ReadCtx;
use anyhow::Result;
use kernel::{OrganismId, RgbColor};
use serde::Serialize;
use std::fmt;
use std::io::Write;
use universe::parts::{Genome as _, Reproduction as _};
use universe::{OrganismState, Reproduction};

const SAMPLE: usize = 400;
const RARE: usize = 100;
const FEWEST: usize = 5;

#[derive(Serialize)]
struct SpeciesView {
    turn: u64,
    living: usize,
    species: Vec<Species>,
}

#[derive(Serialize)]
struct Species {
    typical: OrganismId,
    hunts: bool,
    living: usize,
    scent: RgbColor,
    mass: f64,
    depth: f64,
    plants_per_100_turns: f64,
    prey_per_100_turns: f64,
    instincts: Vec<SharedInstinct>,
}

impl Species {
    fn of(typical: &OrganismState, members: &[&OrganismState], surface: f32) -> Self {
        let sum = |read: fn(&OrganismState) -> f64| members.iter().map(|o| read(o)).sum::<f64>();
        let living = members.len() as f64;
        let hundreds = sum(|o| o.age_turns as f64).max(1.0) / 100.0;
        Self {
            typical: typical.id,
            hunts: typical.genome.body().diet > 0.5,
            living: members.len(),
            scent: typical.genome.body().scent,
            mass: sum(|o| f64::from(o.genome.body().body_mass)) / living,
            depth: f64::from(surface) - sum(|o| f64::from(o.position.y)) / living,
            plants_per_100_turns: sum(|o| o.life.plant_consumptions_count as f64) / hundreds,
            prey_per_100_turns: sum(|o| o.life.prey_consumptions_count as f64) / hundreds,
            instincts: shared(members),
        }
    }
}

impl fmt::Display for Species {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let RgbColor { r, g, b } = self.scent;
        writeln!(
            f,
            "{}, {} living: scent {r:.2} {g:.2} {b:.2}, mass {}, {} deep, {} bites of plankton and {} of flesh per 100 turns",
            if self.hunts { "Hunters" } else { "Grazers" },
            self.living,
            num(self.mass),
            num(self.depth),
            num(self.plants_per_100_turns),
            num(self.prey_per_100_turns),
        )?;
        for instinct in &self.instincts {
            let (percent, weight) = (100.0 * instinct.share, num(instinct.weight));
            writeln!(f, "  {percent:>3.0}%  {} ({weight})", instinct.says)?;
        }
        Ok(())
    }
}

fn split(mut living: Vec<&OrganismState>) -> Vec<(&OrganismState, Vec<&OrganismState>)> {
    let fewest = (living.len() / RARE).max(FEWEST);
    let breeds =
        |a: &OrganismState, b: &OrganismState| Reproduction::compatible(&a.genome, &b.genome);
    let mut species = Vec::new();
    while !living.is_empty() {
        let sample = living.iter().step_by(living.len().div_ceil(SAMPLE));
        let mates = |one: &OrganismState| sample.clone().filter(|other| breeds(one, other)).count();
        let Some(&typical) = sample.clone().max_by_key(|one| mates(one)) else {
            break;
        };
        let (members, others): (Vec<_>, _) = living.into_iter().partition(|o| breeds(typical, o));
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
    let turn = ctx.sim.turn();
    let surface = ctx.sim.universe().sunlight(turn).surface;
    let view = SpeciesView {
        turn,
        living: living.len(),
        species: split(living)
            .into_iter()
            .map(|(typical, members)| Species::of(typical, &members, surface))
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
