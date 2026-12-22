use crate::{checkpoint, dashboards, output::Format, ReadCtx};
use anyhow::{anyhow, ensure, Result};
use config::WorldConfigSource;
use metrics::{ingest_tick, register_existing, register_founders, IntervalSeries, Ledger};
use std::io::BufReader;
use std::path::Path;
use types::{EntityId, OrganismGenome, TickDelta};
use world_sim::Simulation;

pub const DEFAULT_REPORT_EVERY: u64 = 10_000;

pub fn load_founder_genome(path: impl AsRef<Path>) -> Result<OrganismGenome> {
    let path = path.as_ref();
    let file = std::fs::File::open(path)
        .map_err(|e| anyhow!("cannot open seed genome snapshot `{}`: {e}", path.display()))?;
    bincode::deserialize_from(BufReader::new(file)).map_err(|e| {
        anyhow!(
            "cannot decode seed genome snapshot `{}`: {e}",
            path.display()
        )
    })
}

pub struct NewWorldParams<'a> {
    pub config_path: &'a str,
    pub seed: u64,
    pub report_every: Option<u64>,
    pub threads: Option<u32>,
    pub scale: Option<(u32, u32)>,
    pub sets: &'a [(String, String)],
    pub founder_genome_pool: Vec<OrganismGenome>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum OpenMode {
    Read,
    Update,
}

pub struct World {
    sim: Simulation,
    recorder: Option<Recorder>,
}

impl World {
    pub fn create(params: NewWorldParams<'_>) -> Result<Self> {
        let mut config = WorldConfigSource::read(params.config_path)?.resolve(params.sets)?;
        if let Some(threads) = params.threads {
            config.intent_parallel_threads = threads;
        }
        if let Some((width, population)) = params.scale {
            config.world_width = width;
            config.num_organisms = population;
        }
        ensure!(
            params.report_every != Some(0),
            "report_every must be positive"
        );
        let mut sim = Simulation::new_with_founder_genome_pool(
            config,
            params.seed,
            params.founder_genome_pool,
        )?;
        sim.set_experiment_scaled(params.scale.is_some());
        let recorder = params
            .report_every
            .map(|every| start_recording(&sim, every));
        Ok(Self { sim, recorder })
    }

    pub fn open(path: &str, metrics: Option<&str>, mode: OpenMode) -> Result<Self> {
        let (sim, mut recorder) = checkpoint::load_checkpoint(path, metrics)?;
        if mode == OpenMode::Update && metrics.is_some() && recorder.is_none() {
            recorder = Some(start_recording(&sim, DEFAULT_REPORT_EVERY));
        }
        Ok(Self { sim, recorder })
    }

    pub fn save(&self, path: &str, metrics: Option<&str>) -> Result<()> {
        ensure!(
            self.recorder.is_some() == metrics.is_some(),
            "recording and destination metrics must agree"
        );
        checkpoint::save_checkpoint(&self.sim, path, self.recorder.as_ref().zip(metrics))
    }

    pub fn simulation(&self) -> &Simulation {
        &self.sim
    }

    pub fn report_every(&self) -> Option<u64> {
        self.recorder
            .as_ref()
            .map(|rec| rec.intervals.report_every())
    }

    pub fn read(&self, format: Format) -> ReadCtx<'_> {
        ReadCtx {
            sim: &self.sim,
            recorder: self.recorder.as_ref(),
            format,
        }
    }

    pub fn advance(&mut self, n: u64) {
        for _ in 0..n {
            self.tick();
        }
    }

    pub fn tick(&mut self) -> TickDelta {
        let sim = &mut self.sim;
        let delta = sim.tick();
        if let Some(rec) = &mut self.recorder {
            let turn = sim.turn();
            rec.recorded_through_turn = turn;
            ingest_tick(
                &mut rec.ledger,
                &mut rec.intervals,
                &delta,
                sim.action_records(),
            );
            let descendants = rec.ledger.descendant_population();
            let org_deaths = delta
                .removed_positions
                .iter()
                .filter(|r| matches!(r.entity_id, EntityId::Organism(_)))
                .count() as u32;
            rec.samples.push(EcoSample {
                population: delta.metrics.organisms,
                descendants,
                food: sim.foods().len() as u32,
                births: delta.spawned.len() as u32,
                deaths: org_deaths,
                starvations: delta.metrics.starvations_last_turn as u32,
                age_deaths: delta.metrics.age_deaths_last_turn as u32,
                predations: delta.metrics.predations_last_turn as u32,
                consumptions: delta.metrics.consumptions_last_turn as u32,
                reproductions: delta.metrics.reproductions_last_turn as u32,
            });
        }
        delta
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct Recorder {
    pub(super) ledger: Ledger,
    pub(super) intervals: IntervalSeries,
    pub(super) gene_means_at_start: std::collections::BTreeMap<String, f64>,
    pub(super) samples: Vec<EcoSample>,
    pub(super) started_turn: u64,
    pub(super) recorded_through_turn: u64,
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub(super) struct EcoSample {
    pub(super) population: u32,
    pub(super) descendants: u32,
    pub(super) food: u32,
    pub(super) births: u32,
    pub(super) deaths: u32,
    pub(super) starvations: u32,
    pub(super) age_deaths: u32,
    pub(super) predations: u32,
    pub(super) consumptions: u32,
    pub(super) reproductions: u32,
}

fn start_recording(sim: &Simulation, report_every: u64) -> Recorder {
    let mut ledger = Ledger::new();
    let started_turn = sim.turn();
    if started_turn == 0 {
        register_founders(&mut ledger, sim.organisms());
    } else {
        register_existing(&mut ledger, sim.organisms());
    }
    Recorder {
        ledger,
        intervals: IntervalSeries::new(report_every),
        gene_means_at_start: dashboards::gene_means(sim.organisms()),
        samples: Vec::new(),
        started_turn,
        recorded_through_turn: started_turn,
    }
}
