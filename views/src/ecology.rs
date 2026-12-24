use crate::output::{downsample, write_json};
use crate::ReadCtx;
use anyhow::Result;
use metrics::EcoSample;
use serde::Serialize;
use std::io::Write;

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
    pub(super) energy: f64,
}

impl ReadCtx<'_> {
    pub(super) fn census(&self) -> Census {
        let organisms = self.sim.organisms();
        Census {
            turn: self.sim.turn(),
            population: organisms.len(),
            descendants: organisms.iter().filter(|o| o.generation > 0).count(),
            energy: organisms.iter().map(|o| f64::from(o.energy)).sum(),
        }
    }
}

#[derive(Serialize, Default)]
pub(super) struct Deaths {
    pub(super) total: u64,
    pub(super) starvation: u64,
    pub(super) predation: u64,
}

#[derive(Serialize)]
pub(super) struct Trajectory {
    ticks: usize,
    population_series: Vec<f64>,
    births_per_tick: f64,
    deaths_per_tick: f64,
    drunk_per_tick: f64,
    bitten_per_tick: f64,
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
    let (mut drunk, mut bitten) = (0.0, 0.0);
    for sample in samples {
        births += u64::from(sample.births);
        deaths.total += u64::from(sample.deaths);
        deaths.starvation += u64::from(sample.starvations);
        deaths.predation += u64::from(sample.predations);
        drunk += f64::from(sample.meals.water);
        bitten += f64::from(sample.meals.prey);
    }
    let tail = &samples[ticks - (ticks / 5).max(1)..];
    Some(Trajectory {
        ticks,
        population_series: downsample(samples, |x| f64::from(x.population)),
        births_per_tick: births as f64 / n,
        deaths_per_tick: deaths.total as f64 / n,
        drunk_per_tick: drunk / n,
        bitten_per_tick: bitten / n,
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
