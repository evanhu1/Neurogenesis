mod checkpoint;
mod dashboards;
mod ecology;
mod genes;
mod inspection;
pub mod output;
mod scorecard;
mod selection;
mod world;

pub use checkpoint::{destination_metrics, resolve_metrics_path, sibling_metrics_path};
pub use dashboards::{lineage, timeseries};
pub use ecology::{eco, food, state, watch_row};
pub use genes::genome;
pub use inspection::{brain, decide, inspect, BrainView};
pub use scorecard::scorecard;
pub use selection::{find, hist, top, Quantity};
use world::Recorder;
pub use world::{load_founder_genome, NewWorldParams, OpenMode, World, DEFAULT_REPORT_EVERY};

use anyhow::{anyhow, Result};
use output::Format;
use serde_json::json;
use std::io::Write;
use universe::Simulation;

pub struct ReadCtx<'a> {
    sim: &'a Simulation,
    recorder: Option<&'a Recorder>,
    format: Format,
}

impl ReadCtx<'_> {
    fn organism(&self, id: u64) -> Result<&universe::OrganismState> {
        self.sim
            .organism(kernel::OrganismId(id))
            .ok_or_else(|| anyhow!("no live organism with id {id}"))
    }
}

pub fn turn(ctx: &ReadCtx, out: &mut impl Write) -> Result<()> {
    let fmt = ctx.format;
    let t = ctx.sim.turn();
    if fmt.is_json() {
        writeln!(out, "{}", json!({ "turn": t })).map_err(Into::into)
    } else {
        writeln!(out, "turn = {t}").map_err(Into::into)
    }
}
