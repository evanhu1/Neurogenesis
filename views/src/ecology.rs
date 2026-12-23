use crate::output::{downsample, write_json};
use crate::ReadCtx;
use anyhow::Result;
use metrics::EcoSample;
use serde::Serialize;
use std::io::Write;
use universe::{FoodKind, Simulation};

#[derive(Serialize)]
pub(super) struct EcoView {
    #[serde(flatten)]
    pub(super) census: Census,
    pub(super) trajectory: Option<Trajectory>,
    #[serde(skip_serializing_if = "Option::is_none")]
    note: Option<&'static str>,
}

#[derive(Serialize)]
pub(super) struct Census {
    turn: u64,
    pub(super) population: usize,
    pub(super) descendants: usize,
    pub(super) food: Food,
}

#[derive(Serialize)]
pub(super) struct Food {
    pub(super) plants: u64,
    pub(super) corpses: u64,
    pub(super) total_energy: f64,
}

impl ReadCtx<'_> {
    pub(super) fn census(&self) -> Census {
        let organisms = self.sim.organisms();
        Census {
            turn: self.sim.turn(),
            population: organisms.len(),
            descendants: organisms.iter().filter(|o| o.generation > 0).count(),
            food: food_summary(self.sim),
        }
    }
}

fn food_summary(sim: &Simulation) -> Food {
    let mut plants = 0;
    let mut corpses = 0;
    let mut total_energy = 0.0;
    for food in sim.items() {
        match food.kind {
            FoodKind::Plant => plants += 1,
            FoodKind::Corpse => corpses += 1,
        }
        total_energy += f64::from(food.energy);
    }
    Food {
        plants,
        corpses,
        total_energy,
    }
}

#[derive(Serialize, Default)]
pub(super) struct Deaths {
    pub(super) total: u64,
    pub(super) starvation: u64,
    pub(super) sunburn: u64,
    pub(super) age: u64,
    pub(super) predation: u64,
    pub(super) other: u64,
}

#[derive(Serialize)]
pub(super) struct Trajectory {
    ticks: usize,
    population_series: Vec<f64>,
    food_series: Vec<f64>,
    births_per_tick: f64,
    deaths_per_tick: f64,
    consumptions_per_tick: f64,
    predations_per_tick: f64,
    pub(super) deaths_by_cause: Deaths,
    carrying_capacity_est: f64,
}

fn trajectory(samples: &[EcoSample]) -> Option<Trajectory> {
    if samples.is_empty() {
        return None;
    }
    let ticks = samples.len();
    let n = ticks as f64;
    let mut deaths = Deaths::default();
    let mut births = 0u64;
    let mut consumptions = 0.0;
    let mut predations = 0.0;
    for sample in samples {
        births += u64::from(sample.births);
        deaths.total += u64::from(sample.deaths);
        deaths.starvation += u64::from(sample.starvations);
        deaths.sunburn += u64::from(sample.sunburns);
        deaths.age += u64::from(sample.age_deaths);
        deaths.predation += u64::from(sample.predations);
        consumptions += f64::from(sample.consumptions);
        predations += f64::from(sample.predations);
    }
    let known = deaths.starvation + deaths.sunburn + deaths.age + deaths.predation;
    deaths.other = deaths.total.saturating_sub(known);
    let tail = &samples[ticks - (ticks / 5).max(1)..];
    Some(Trajectory {
        ticks,
        population_series: downsample(samples, |x| f64::from(x.population)),
        food_series: downsample(samples, |x| f64::from(x.food)),
        births_per_tick: births as f64 / n,
        deaths_per_tick: deaths.total as f64 / n,
        consumptions_per_tick: consumptions / n,
        predations_per_tick: predations / n,
        deaths_by_cause: deaths,
        carrying_capacity_est: tail.iter().map(|x| f64::from(x.population)).sum::<f64>()
            / tail.len() as f64,
    })
}

pub(super) fn eco_view(ctx: &ReadCtx) -> EcoView {
    let trajectory = trajectory(&ctx.recorder.samples);
    EcoView {
        census: ctx.census(),
        note: trajectory
            .is_none()
            .then_some("Advance the world to see historical data."),
        trajectory,
    }
}

pub fn eco(ctx: &ReadCtx, out: &mut impl Write) -> Result<()> {
    write_json(out, eco_view(ctx))
}
