use crate::genes::{means, traits};
use crate::{checkpoint, output::Format, ReadCtx};
use anyhow::{anyhow, ensure, Result};
use bincode::Options;
use kernel::{override_settings, resolve_settings};
use metrics::{
    ingest_tick, register_existing, register_founders, EcoSample, IntervalSeries, Ledger, Lives,
};
use std::cell::OnceCell;
use std::path::Path;
use universe::{Genome, Simulation, TickDelta};

pub const DEFAULT_REPORT_EVERY: u64 = 100;

pub fn load_founder_genome(path: impl AsRef<Path>) -> Result<Genome> {
    let path = path.as_ref();
    let bytes = std::fs::read(path)
        .map_err(|e| anyhow!("cannot open seed genome snapshot `{}`: {e}", path.display()))?;
    let whole = bincode::DefaultOptions::new().with_fixint_encoding();
    whole.deserialize(&bytes).map_err(|e| {
        anyhow!(
            "cannot decode seed genome snapshot `{}`: {e}",
            path.display()
        )
    })
}

fn finite(genome: &Genome) -> bool {
    let scents = [genome.skin, genome.mouth, genome.nose];
    let mut weights = genome.weights.iter().flatten();
    scents.iter().all(|scent| scent.is_finite()) && weights.all(|weight| weight.is_finite())
}

pub struct NewWorldParams<'a> {
    pub seed: u64,
    pub report_every: u64,
    pub threads: Option<u32>,
    pub sets: &'a [(String, String)],
    pub founders: Vec<Genome>,
    pub lives: bool,
}

pub struct World {
    sim: Simulation,
    recorder: Recorder,
}

impl World {
    pub fn create(params: NewWorldParams<'_>) -> Result<Self> {
        let settings = resolve_settings(params.sets)?;
        ensure!(params.report_every != 0, "report_every must be positive");
        ensure!(
            params.founders.iter().all(finite),
            "a founder's genome holds a number that is not finite"
        );
        let mut sim = Simulation::with_founders(settings, params.seed, params.founders)?;
        if let Some(threads) = params.threads {
            sim.set_threads(threads);
        }
        let mut recorder = Recorder::start(&sim, params.report_every);
        if params.lives {
            recorder.lives = Some(record_founders(&sim));
        }
        Ok(Self { sim, recorder })
    }

    pub fn open(path: &str) -> Result<Self> {
        let (sim, recorder) = checkpoint::load(path)?;
        let recorder = recorder.unwrap_or_else(|| Recorder::start(&sim, DEFAULT_REPORT_EVERY));
        Ok(Self { sim, recorder })
    }

    pub fn save(&self, path: &str) -> Result<()> {
        checkpoint::save(&self.sim, &self.recorder, path)
    }

    pub fn change(&mut self, sets: &[(String, String)]) -> Result<()> {
        let settings = override_settings(self.sim.settings().clone(), sets)?;
        self.sim.change_settings(settings)?;
        let turn = self.sim.turn();
        let changes = sets
            .iter()
            .map(|(key, value)| (turn, format!("{key}={value}")));
        self.recorder.changes.extend(changes);
        Ok(())
    }

    pub fn set_threads(&mut self, threads: u32) {
        self.sim.set_threads(threads);
    }

    pub fn simulation(&self) -> &Simulation {
        &self.sim
    }

    pub fn read(&self, format: Format) -> ReadCtx<'_> {
        ReadCtx {
            sim: &self.sim,
            recorder: &self.recorder,
            format,
            kinds: OnceCell::new(),
        }
    }

    pub fn advance(&mut self, n: u64) {
        for _ in 0..n {
            self.tick();
        }
    }

    pub fn tick(&mut self) -> TickDelta {
        let sim = &mut self.sim;
        let rec = &mut self.recorder;
        let delta = sim.tick();
        rec.samples.push(ingest_tick(
            &mut rec.ledger,
            &mut rec.intervals,
            rec.lives.as_mut(),
            &delta,
            sim.organisms(),
        ));
        if let Some(lives) = &mut rec.lives {
            lives.observe(&delta);
            for event in &delta.reproduction_events {
                let child = sim.organism(event.child_id).expect("a newborn is alive");
                lives.birth(delta.turn, traits(&child.genome).map(|(_, value)| value));
            }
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
    pub(super) lives: Option<Lives>,
    pub(super) changes: Vec<(u64, String)>,
    pub(super) started_turn: u64,
}

impl Recorder {
    fn start(sim: &Simulation, report_every: u64) -> Self {
        let mut ledger = Ledger::new();
        let started_turn = sim.turn();
        if started_turn == 0 {
            register_founders(&mut ledger, sim.organisms());
        } else {
            register_existing(&mut ledger, sim.organisms());
        }
        Self {
            ledger,
            intervals: IntervalSeries::new(report_every),
            gene_means_at_start: means(sim.organisms()),
            samples: Vec::new(),
            lives: None,
            changes: Vec::new(),
            started_turn,
        }
    }

    pub(super) fn covers(&self, sim: &Simulation) -> bool {
        self.started_turn + self.samples.len() as u64 == sim.turn()
    }
}

fn record_founders(sim: &Simulation) -> Lives {
    let founders = sim.organisms();
    let mut lives = Lives::new(founders.iter().map(|founder| founder.position));
    for founder in founders {
        lives.birth(0, traits(&founder.genome).map(|(_, value)| value));
    }
    lives
}
