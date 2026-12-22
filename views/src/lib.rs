mod checkpoint;
mod dashboards;
mod ecology;
mod genes;
mod inspect_ext;
pub mod output;
mod scorecard;
mod selection;
mod world;

pub use checkpoint::{destination_metrics, resolve_metrics_path, sibling_metrics_path};
pub use dashboards::{lineage, timeseries};
pub use ecology::{eco, food, state, watch_row};
pub use genes::genome;
pub use inspect_ext::{brain, decide, BrainView};
pub use scorecard::scorecard;
pub use selection::{find, hist, top, Field};
use world::Recorder;
pub use world::{load_founder_genome, NewWorldParams, OpenMode, World, DEFAULT_REPORT_EVERY};

use anyhow::{anyhow, Result};
use output::Format;
use serde_json::json;
use std::io::Write;
use world_sim::Simulation;

pub struct ReadCtx<'a> {
    sim: &'a Simulation,
    recorder: Option<&'a Recorder>,
    format: Format,
}

impl ReadCtx<'_> {
    fn organism(&self, id: u64) -> Result<&types::OrganismState> {
        self.sim
            .organism(types::OrganismId(id))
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

pub fn inspect(ctx: &ReadCtx, id: u64, out: &mut impl Write) -> Result<()> {
    let fmt = ctx.format;
    let sim = ctx.sim;
    let o = ctx.organism(id)?;
    let rec = sim.action_record(o.id);
    if fmt.is_json() {
        let value = json!({
            "id": o.id, "position": o.position, "facing": o.facing, "forward": o.facing.forward(),
            "energy": o.energy, "health": o.health, "max_health": o.max_health, "age": o.age_turns,
            "generation": o.generation, "species": o.species_id,
            "last_action": o.last_action_taken, "last_decision": rec, "consumptions": o.consumptions_count,
            "plant_consumptions": o.plant_consumptions_count, "prey_consumptions": o.prey_consumptions_count,
            "reproduction_ready": sim.reproduction_ready(o),
            "reproductions": o.reproductions_count, "genome": o.genome, "action_logits": o.brain.action,
            "synapses": o.brain.synapse_count,
        });
        return writeln!(out, "{value}").map_err(Into::into);
    }
    writeln!(out, "organism {id}:")?;
    writeln!(
        out,
        "  pos={:.4} forward={:.4} energy={:.2} health={:.2}/{:.2} age={} gen={} species={}",
        o.position,
        o.facing.forward(),
        o.energy,
        o.health,
        o.max_health,
        o.age_turns,
        o.generation,
        o.species_id.0
    )?;
    writeln!(
        out,
        "  last_action={:?} consumptions={} (plant={}, prey={}) offspring={} reproduction_ready={}",
        o.last_action_taken,
        o.consumptions_count,
        o.plant_consumptions_count,
        o.prey_consumptions_count,
        o.reproductions_count,
        sim.reproduction_ready(o)
    )?;
    let g = &o.genome;
    writeln!(
        out,
        "  genome: num_neurons={} synapses={} vision_distance={} recurrent_inputs={} | hebb_eta={:.4} juv_scale={:.3} elig_ret={:.3} max_dw={:.4} prune={:.4} | maturity={} body_mass={} max_age={}",
        g.topology.num_neurons,
        o.brain.synapse_count,
        g.topology.vision_distance,
        g.topology.recurrent_inputs,
        g.plasticity.hebb_eta_gain,
        g.plasticity.juvenile_eta_scale,
        g.plasticity.eligibility_retention,
        g.plasticity.max_weight_delta_per_tick,
        g.plasticity.synapse_prune_threshold,
        g.lifecycle.age_of_maturity,
        g.lifecycle.body_mass,
        g.lifecycle.max_organism_age,
    )?;
    write!(out, "  action logits:")?;
    for a in &o.brain.action {
        write!(out, " {:?}={:.3}", a.action_type, a.logit)?;
    }
    writeln!(out)?;
    if let Some(rec) = rec {
        writeln!(
            out,
            "  this-tick: selected={:?} failed={} food_visible(sectors)={:?} utilization={:.3}",
            rec.selected_action, rec.action_failed, rec.food_visible, rec.utilization
        )?;
    }
    Ok(())
}
