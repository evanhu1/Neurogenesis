use crate::diet::Diet;
use crate::instincts::{shared, SharedInstinct};
use crate::output::{num, write_json};
use crate::selection::select;
use crate::ReadCtx;
use anyhow::Result;
use kernel::{OrganismId, Vec3};
use serde::Serialize;
use std::fmt;
use std::io::Write;
use universe::{fit, Genome, OrganismState};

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
    skin: Vec3,
    mouth: Vec3,
    nose: Vec3,
    energy: f64,
    diet: Diet,
    prey: Vec<OrganismId>,
    known: Vec<OrganismId>,
    instincts: Vec<SharedInstinct>,
}

impl Species {
    fn of(typical: &OrganismState, members: &[&OrganismState], others: &[&OrganismState]) -> Self {
        let sum = |read: fn(&OrganismState) -> f64| members.iter().map(|o| read(o)).sum::<f64>();
        let mut diet = Diet::default();
        for member in members {
            diet.add(member.life.meals);
        }
        let Genome {
            skin, mouth, nose, ..
        } = typical.genome;
        let suited = |organ: Vec3| {
            let suited = others.iter().filter(|o| fit(organ, o.genome.skin) > ALIKE);
            suited.map(|o| o.id).collect()
        };
        Self {
            typical: typical.id,
            living: members.len(),
            skin,
            mouth,
            nose,
            energy: sum(|o| o.energy.into()) / members.len() as f64,
            diet: diet.per_100(sum(|o| o.age_turns as f64)),
            prey: suited(mouth),
            known: suited(nose),
            instincts: shared(members),
        }
    }
}

impl fmt::Display for Species {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [water, prey] = self.diet.cells();
        writeln!(
            f,
            "{} {}, {} living: skin {:.1}, mouth {:.1}, nose {:.1}, energy {}. In 100 turns it takes {water} from the water and {prey} from prey",
            self.diet.living(),
            self.typical.0,
            self.living,
            self.skin,
            self.mouth,
            self.nose,
            num(self.energy),
        )?;
        for (organ, others) in [("mouth", &self.prey), ("nose", &self.known)] {
            let others = others.iter().map(|id| id.0.to_string());
            let others: Vec<_> = others.collect();
            if !others.is_empty() {
                writeln!(f, "  its {organ} suits {}", others.join(", "))?;
            }
        }
        for instinct in &self.instincts {
            let (percent, weight) = (100.0 * instinct.share, num(instinct.weight));
            writeln!(f, "  {percent:>3.0}%  {} ({weight})", instinct.says)?;
        }
        Ok(())
    }
}

fn alike(one: &OrganismState, other: &OrganismState) -> bool {
    let (mine, its) = (&one.genome, &other.genome);
    fit(mine.skin, its.skin) > ALIKE && fit(mine.mouth, its.mouth) > ALIKE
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
