mod checkpoint;
mod dashboards;
mod ecology;
mod genes;
mod inspection;
mod instincts;
mod kinds;
pub mod output;
mod scorecard;
mod selection;
mod show;
mod species;
mod world;

pub use dashboards::{column_names, generations, history, timeseries, HistoryTable};
pub use ecology::eco;
pub use genes::genome;
pub use inspection::{brain, life, BrainView};
pub use instincts::{instincts_of, LiveInstinct};
pub use kinds::kinds;
pub use scorecard::scorecard;
pub use selection::{field_names, find, hist, FindOptions};
pub use show::{changed_settings, show};
pub use species::species;
use world::Recorder;
pub use world::{load_founder_genome, NewWorldParams, World, DEFAULT_REPORT_EVERY};

use anyhow::{anyhow, Result};
use metrics::{Kinds, Lives};
use output::Format;
use std::cell::OnceCell;
use universe::Simulation;

pub struct ReadCtx<'a> {
    sim: &'a Simulation,
    recorder: &'a Recorder,
    format: Format,
    kinds: OnceCell<Kinds>,
}

impl ReadCtx<'_> {
    fn organism(&self, id: u64) -> Result<&universe::OrganismState> {
        self.sim
            .organism(kernel::OrganismId(id))
            .ok_or_else(|| anyhow!("no live organism with id {id}"))
    }

    fn lives(&self) -> Result<&Lives> {
        let lives = self.recorder.lives.as_ref();
        lives.ok_or_else(|| {
            anyhow!("this world has no record of past lives; make it with `cli new` to keep one")
        })
    }

    fn kinds(&self) -> Result<&Kinds> {
        let lives = self.lives()?;
        Ok(self.kinds.get_or_init(|| {
            let living = self.sim.organisms().iter().map(|o| o.id.0);
            lives.kinds(living)
        }))
    }
}
