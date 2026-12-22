//! views — the shared data plane for the NeuroGenesis research tooling.
//!
//! Owns world/metric-sidecar file IO, recording-aware advancement, world
//! construction, and every read command as a function that renders to a writer
//! (text or JSON, chosen per call). Both `cli` (agent-facing shell) and
//! `sim-server` (the human-facing web backend) are thin frontends over this
//! crate, so the numbers the agent and the researcher see are identical by
//! construction.
//!
//! Read commands take a [`ReadCtx`] (a borrowed view of a loaded world + its
//! optional metric recorder) and write to any [`std::io::Write`]. They are pure
//! reads: no world mutation, no `--out`.

mod checkpoint;
pub mod dashboards;
pub mod inspect_ext;
pub mod output;

// Flat re-exports so callers use `views::eco` / `views::find` alongside
// the reads defined directly in this module (`state`, `scorecard`, …).
pub use checkpoint::{destination_metrics, load_checkpoint, save_checkpoint};
pub use dashboards::{eco, genome, lineage, timeseries};
pub use inspect_ext::{brain, decide, find};

use anyhow::{anyhow, Result};
use config::{load_world_config_from_path, world_config_from_toml_parts, WorldConfig};
use metrics::{
    compute_scorecard, ingest_tick, register_existing, register_founders, IntervalMetrics,
    IntervalSeries, Ledger, Scorecard,
};
use output::{opt, Format, Stats};
use serde_json::json;
use std::io::Write;
use std::path::{Path, PathBuf};
use types::EntityId;
use world_sim::Simulation;

/// Resumable ecological history, bound on disk to one exact world checkpoint.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct Recorder {
    pub ledger: Ledger,
    pub intervals: IntervalSeries,
    gene_means_at_start: std::collections::BTreeMap<String, f64>,
    pub samples: Vec<EcoSample>,
    /// Turn at which recording began. `> 0` means already-alive organisms were
    /// back-registered with partial lifetime counters (windows are approximate).
    pub started_turn: u64,
    pub recorded_through_turn: u64,
}

/// One per recorded tick: a cheap, whole-world ecology snapshot from the
/// `TickDelta` metrics (no extra organism scans), powering `eco`/`timeseries`.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct EcoSample {
    pub population: u32,
    pub descendants: u32,
    pub food: u32,
    pub births: u32,
    pub deaths: u32,
    pub starvations: u32,
    pub age_deaths: u32,
    pub predations: u32,
    pub consumptions: u32,
    pub reproductions: u32,
}

/// A borrowed, read-only view of a loaded world plus its optional metric
/// recorder — the argument every read command takes. `format`/`scaled` carry
/// the caller's presentation defaults (per-command `--json`/`--text` still
/// override `format`).
pub struct ReadCtx<'a> {
    pub sim: &'a Simulation,
    pub recorder: Option<&'a Recorder>,
    pub report_every: u64,
    pub format: Format,
    pub scaled: bool,
}

impl ReadCtx<'_> {
    /// Ecological outcomes pooled over the latest reporting intervals.
    pub fn live_scorecard(&self) -> Option<(Scorecard, usize, bool)> {
        let rec = self.recorder?;
        let intervals = rec.intervals.snapshot();
        let mut scores = compute_scorecard(&intervals);
        scores.window_start_tick = scores.window_start_tick.max(rec.started_turn);
        scores.window_end_tick = scores.window_end_tick.max(rec.started_turn);
        Some((
            scores,
            intervals.len(),
            rec.started_turn > 0 || rec.recorded_through_turn != self.sim.turn(),
        ))
    }

    pub fn live_intervals(&self) -> Option<Vec<IntervalMetrics>> {
        let rec = self.recorder?;
        Some(rec.intervals.snapshot())
    }
}

/// Strip `--json` / `--text` from `args`, returning the effective format (the
/// per-command flag overriding `default`) and the rest.
pub fn take_format<'a>(default: Format, args: &[&'a str]) -> (Format, Vec<&'a str>) {
    let mut fmt = default;
    let mut rest = Vec::with_capacity(args.len());
    for &a in args {
        match a {
            "--json" => fmt = Format::Json,
            "--text" => fmt = Format::Text,
            _ => rest.push(a),
        }
    }
    (fmt, rest)
}

// ---------------------------------------------------------------------------
// World / metric-sidecar file IO
// ---------------------------------------------------------------------------

/// Resolve the metric sidecar path: `None` when `no_metrics`; the explicit path
/// when given; otherwise the `<world>.metrics` sibling.
pub fn resolve_metrics_path(
    world_path: &str,
    explicit: Option<&str>,
    no_metrics: bool,
) -> Option<String> {
    if no_metrics {
        return None;
    }
    if let Some(p) = explicit {
        return Some(p.to_string());
    }
    Some(sibling_metrics_path(world_path))
}

/// The `<world>.metrics` sibling path for a world file.
pub fn sibling_metrics_path(world_path: &str) -> String {
    PathBuf::from(world_path)
        .with_extension("metrics")
        .to_string_lossy()
        .into_owned()
}

// ---------------------------------------------------------------------------
// Config construction
// ---------------------------------------------------------------------------

/// Build a `WorldConfig` from a config file path + inline `--set` overrides.
/// No overrides → the plain loader.
pub fn world_config_with_overrides(
    config_path: &str,
    sets: &[(String, String)],
) -> Result<WorldConfig> {
    if sets.is_empty() {
        return load_world_config_from_path(Path::new(config_path));
    }
    let world_raw = std::fs::read_to_string(config_path)
        .map_err(|e| anyhow!("reading config `{config_path}`: {e}"))?;
    let seed_genome_path = Path::new(config_path).with_file_name("seed_genome.toml");
    let seed_genome_raw = std::fs::read_to_string(&seed_genome_path)
        .map_err(|e| anyhow!("reading {}: {e}", seed_genome_path.display()))?;
    world_config_from_raw_overrides(&world_raw, &seed_genome_raw, sets)
}

/// The patch+reparse half of [`world_config_with_overrides`], taking raw TOML so
/// a caller (`sweep`) can read the config files once and reuse them across many
/// override-sets.
pub fn world_config_from_raw_overrides(
    world_raw: &str,
    seed_genome_raw: &str,
    sets: &[(String, String)],
) -> Result<WorldConfig> {
    let patched = apply_config_overrides(world_raw, sets, false)?;
    let seed = apply_config_overrides(seed_genome_raw, sets, true)?;
    world_config_from_toml_parts(&patched, &seed)
        .map_err(|e| anyhow!("config after --set failed schema validation: {e}"))
}

/// Seed genome settings use a `seed.` prefix. Unqualified names belong to
/// the world, even if both files happen to contain a field with the same name.
fn apply_config_overrides<'a>(
    raw: &'a str,
    sets: &[(String, String)],
    seed: bool,
) -> Result<std::borrow::Cow<'a, str>> {
    let mut settings = sets
        .iter()
        .filter(|(key, _)| key.starts_with("seed.") == seed)
        .peekable();
    if settings.peek().is_none() {
        return Ok(raw.into());
    }
    let mut doc: toml::Table = raw
        .parse()
        .map_err(|e| anyhow!("config TOML parse failed: {e}"))?;
    for (name, val) in settings {
        let key = name.strip_prefix("seed.").unwrap_or(name);
        if !set_in_tables(&mut doc, key, &coerce_toml_value(val)) {
            anyhow::bail!("unknown setting `{name}`");
        }
    }
    Ok(toml::to_string(&doc)?.into())
}

/// Set `key` in the first `[section]` sub-table that already contains it.
/// Returns true if a home was found.
fn set_in_tables(doc: &mut toml::Table, key: &str, value: &toml::Value) -> bool {
    if doc.contains_key(key) {
        doc.insert(key.to_string(), value.clone());
        return true;
    }
    for (_, v) in doc.iter_mut() {
        if let toml::Value::Table(section) = v {
            if section.contains_key(key) {
                section.insert(key.to_string(), value.clone());
                return true;
            }
        }
    }
    false
}

fn coerce_toml_value(raw: &str) -> toml::Value {
    if let Ok(i) = raw.parse::<i64>() {
        return toml::Value::Integer(i);
    }
    if let Ok(f) = raw.parse::<f64>() {
        return toml::Value::Float(f);
    }
    if let Ok(b) = raw.parse::<bool>() {
        return toml::Value::Boolean(b);
    }
    toml::Value::String(raw.to_string())
}

// ---------------------------------------------------------------------------
// World construction + recording-aware advancement
// ---------------------------------------------------------------------------

/// Inputs to [`build_world`] — a config path plus the overrides `new` accepts.
pub struct NewWorldParams {
    pub config_path: String,
    pub seed: u64,
    pub report_every: u64,
    pub threads: Option<u32>,
    pub scale: Option<(u32, u32)>,
    pub sets: Vec<(String, String)>,
    pub founder_genome_pool: Vec<types::OrganismGenome>,
}

/// A freshly constructed world plus the derived flags a caller reports/persists.
pub struct BuiltWorld {
    pub sim: Simulation,
    pub report_every: u64,
    pub scaled: bool,
}

/// Construct a world from a config file + inline `--set` overrides + optional
/// `--scale`/`--threads`. Presentation (the `new` summary line) stays with the
/// caller; this only builds.
pub fn build_world(params: NewWorldParams) -> Result<BuiltWorld> {
    let mut config = world_config_with_overrides(&params.config_path, &params.sets)?;
    if let Some(t) = params.threads {
        config.intent_parallel_threads = t;
    }
    if let Some((w, p)) = params.scale {
        config.world_width = w;
        config.num_organisms = p;
    }
    let mut sim =
        Simulation::new_with_founder_genome_pool(config, params.seed, params.founder_genome_pool)?;
    sim.set_experiment_scaled(params.scale.is_some());
    Ok(BuiltWorld {
        sim,
        report_every: params.report_every,
        scaled: params.scale.is_some(),
    })
}

/// Begin recording on a world: build a fresh ledger and back-register the live
/// population (founders exactly at turn 0, otherwise a partial window). Used when
/// `new` mints a sidecar and when a mutating command finds no existing sidecar.
pub fn start_recording(sim: &Simulation, report_every: u64) -> Recorder {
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

/// Advance `n` ticks. When a recorder is passed, each tick's delta is fed to the
/// ledger via the shared `ingest_tick`; otherwise this is the fast,
/// allocation-free scrub path (delta dropped).
pub fn advance(sim: &mut Simulation, mut recorder: Option<&mut Recorder>, n: u64) {
    for _ in 0..n {
        tick_recording(sim, recorder.as_deref_mut());
    }
}

/// Advance the simulation exactly one tick, feeding the delta to the recorder
/// ledger when one is present, and return the delta. This is the per-tick unit
/// behind [`advance`]; a resident driver (e.g. the server's live stream) uses
/// the returned delta to animate while still recording metrics identically.
pub fn tick_recording(sim: &mut Simulation, recorder: Option<&mut Recorder>) -> types::TickDelta {
    let delta = sim.tick();
    if let Some(rec) = recorder {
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

// ---------------------------------------------------------------------------
// Reads (formerly `impl App` methods in cli/src/main.rs)
// ---------------------------------------------------------------------------

pub fn turn(ctx: &ReadCtx, args: &[&str], out: &mut impl Write) -> Result<()> {
    let (fmt, _) = take_format(ctx.format, args);
    let t = ctx.sim.turn();
    if fmt.is_json() {
        writeln!(out, "{}", json!({ "turn": t })).map_err(Into::into)
    } else {
        writeln!(out, "turn = {t}").map_err(Into::into)
    }
}

pub fn scorecard(ctx: &ReadCtx, args: &[&str], out: &mut impl Write) -> Result<()> {
    let (fmt, _) = take_format(ctx.format, args);
    let Some((p, n_intervals, partial)) = ctx.live_scorecard() else {
        anyhow::bail!("recording is off; advance a world with a metric sidecar before `scorecard`");
    };
    let intervals = ctx.live_intervals().unwrap_or_default();
    if fmt.is_json() {
        let mut v = scorecard_value(&p, n_intervals, partial);
        v["scaled"] = json!(ctx.scaled);
        v["granular"] = json!({
            "report_every": ctx.report_every,
            "window_start_tick": p.window_start_tick,
            "window_end_tick": p.window_end_tick,
            "intervals": intervals,
        });
        return writeln!(out, "{v}").map_err(Into::into);
    }
    let tag = match (partial, ctx.scaled) {
        (true, true) => "  [PARTIAL window; scaled: non-canonical]",
        (true, false) => "  [PARTIAL window]",
        (false, true) => "  [scaled: non-canonical]",
        (false, false) => "",
    };
    writeln!(
        out,
        "scorecard over ({}, {}]  ({n_intervals} interval(s), report_every={}){tag}",
        p.window_start_tick, p.window_end_tick, ctx.report_every
    )?;
    let outcomes = p.outcomes;
    let c = outcomes.counts;
    writeln!(
        out,
        "  {} active organism-turns, {} births, {} deaths, {} kills",
        c.organism_turns, c.births, c.deaths, c.kills
    )?;
    writeln!(
        out,
        "  meals per organism-turn   plants {}   direct prey {}   carrion {}",
        opt(outcomes.plant_consumption_rate, 4),
        opt(outcomes.prey_consumption_rate, 4),
        opt(outcomes.carrion_consumption_rate, 4)
    )?;
    writeln!(
        out,
        "  attacked when prey in reach   {}/{} ({})",
        c.attacks_in_reach,
        c.prey_opportunities,
        opt(outcomes.attack_opportunity_rate, 4)
    )?;
    writeln!(
        out,
        "  offspring alive at age {}   {}/{} ({})",
        p.survival_age,
        c.survived,
        c.survival_eligible,
        opt(outcomes.offspring_survival_rate, 4)
    )?;
    writeln!(
        out,
        "  intervals (turn, plants, direct prey, carrion, attack frequency, survival)"
    )?;
    for m in &intervals {
        let in_window = m.tick > p.window_start_tick && m.tick <= p.window_end_tick;
        writeln!(
            out,
            "  {}{:>7}  {} {} {} {} {}",
            if in_window { "*" } else { " " },
            m.tick,
            opt(m.outcomes.plant_consumption_rate, 4),
            opt(m.outcomes.prey_consumption_rate, 4),
            opt(m.outcomes.carrion_consumption_rate, 4),
            opt(m.outcomes.attack_opportunity_rate, 4),
            opt(m.outcomes.offspring_survival_rate, 4),
        )?;
    }
    Ok(())
}

pub fn state(ctx: &ReadCtx, args: &[&str], out: &mut impl Write) -> Result<()> {
    let (fmt, _) = take_format(ctx.format, args);
    let scorecard = ctx.live_scorecard();
    let scaled = ctx.scaled;
    let sim = ctx.sim;
    let orgs = sim.organisms();
    let pop = orgs.len();
    let descendants = orgs.iter().filter(|o| o.generation > 0).count();
    let m = sim.metrics().clone();
    let turn = sim.turn();

    let energy = Stats::of(&orgs.iter().map(|o| o.energy as f64).collect::<Vec<_>>());
    let health = Stats::of(&orgs.iter().map(|o| o.health as f64).collect::<Vec<_>>());
    let age = Stats::of(&orgs.iter().map(|o| o.age_turns as f64).collect::<Vec<_>>());
    let gen = Stats::of(&orgs.iter().map(|o| o.generation as f64).collect::<Vec<_>>());

    let (plants, corpses, food_energy) = food_summary(sim);

    if fmt.is_json() {
        let mut v = json!({
            "turn": turn,
            "population": pop,
            "descendants": descendants,
            "founders": pop - descendants,
            "energy": energy.map(|s| s.json()),
            "health": health.map(|s| s.json()),
            "age_turns": age.map(|s| s.json()),
            "generation": gen.map(|s| s.json()),
            "world": { "dimensions": 3, "width": sim.config().world_width, "volume": f64::from(sim.config().world_width).powi(3), "terrain_bodies": sim.terrain().len() },
            "food": { "regrowing": sim.regrowing_plants(), "plants": plants, "corpses": corpses, "total_energy": food_energy },
            "last_turn": {
                "consumptions": m.consumptions_last_turn,
                "predations": m.predations_last_turn,
                "reproductions": m.reproductions_last_turn,
                "starvations": m.starvations_last_turn,
                "age_deaths": m.age_deaths_last_turn,
            },
            "scaled": scaled,
        });
        if let Some((p, n, partial)) = scorecard {
            v["scorecard"] = scorecard_value(&p, n, partial);
        }
        return writeln!(out, "{v}").map_err(Into::into);
    }

    let fmt_stats = |s: Option<Stats>| s.map(|s| s.text()).unwrap_or_else(|| "(none)".into());
    writeln!(
        out,
        "turn = {turn}{}",
        if scaled {
            "  [scaled: non-canonical]"
        } else {
            ""
        }
    )?;
    writeln!(
        out,
        "population = {pop}  (descendants gen>0 = {descendants}, founders = {})",
        pop - descendants
    )?;
    writeln!(out, "  energy:     {}", fmt_stats(energy))?;
    writeln!(out, "  health:     {}", fmt_stats(health))?;
    writeln!(out, "  age_turns:  {}", fmt_stats(age))?;
    writeln!(out, "  generation: {}", fmt_stats(gen))?;
    writeln!(
        out,
        "food: plants={plants} corpses={corpses} total_energy={food_energy:.0}"
    )?;
    writeln!(
        out,
        "last-turn: consumptions={} predations={} reproductions={} starvations={} age_deaths={}",
        m.consumptions_last_turn,
        m.predations_last_turn,
        m.reproductions_last_turn,
        m.starvations_last_turn,
        m.age_deaths_last_turn,
    )?;
    if let Some((p, _, partial)) = scorecard {
        writeln!(
            out,
            "metrics: plant_rate {} | prey_rate {} | carrion_rate {} | survival {}{}",
            opt(p.outcomes.plant_consumption_rate, 4),
            opt(p.outcomes.prey_consumption_rate, 4),
            opt(p.outcomes.carrion_consumption_rate, 4),
            opt(p.outcomes.offspring_survival_rate, 4),
            if partial { "  [PARTIAL]" } else { "" },
        )?;
    }
    Ok(())
}

pub fn food(ctx: &ReadCtx, args: &[&str], out: &mut impl Write) -> Result<()> {
    let (fmt, _) = take_format(ctx.format, args);
    let sim = ctx.sim;
    let (plants, corpses, energy) = food_summary(sim);
    let total = plants + corpses;
    let volume = f64::from(sim.config().world_width).powi(3);
    let density = total as f64 / volume;
    if fmt.is_json() {
        return writeln!(
            out,
            "{}",
            json!({
                "plants": plants,
                "corpses": corpses,
                "total": total,
                "total_energy": energy,
                "regrowing": sim.regrowing_plants(),
                "density": density,
                "volume": volume,
            })
        )
        .map_err(Into::into);
    }
    writeln!(
        out,
        "food: plants={plants} corpses={corpses} total={total} total_energy={energy:.0} \
         density={density:.4} per cubic unit"
    )
    .map_err(Into::into)
}

pub fn inspect(ctx: &ReadCtx, args: &[&str], out: &mut impl Write) -> Result<()> {
    let (fmt, rest) = take_format(ctx.format, args);
    let id: u64 = rest
        .first()
        .ok_or_else(|| anyhow!("inspect needs an organism id"))?
        .parse()?;
    let sim = ctx.sim;
    let idx = sim
        .organisms()
        .iter()
        .position(|o| o.id.0 == id)
        .ok_or_else(|| anyhow!("no live organism with id {id}"))?;
    let o = &sim.organisms()[idx];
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

fn read_field<'a>(command: &str, args: &[&'a str]) -> Result<&'a str> {
    let field = *args
        .first()
        .ok_or_else(|| anyhow!("{command} needs a field"))?;
    if !inspect_ext::is_field(field) {
        anyhow::bail!(
            "unknown field `{field}`, valid fields: {}",
            inspect_ext::FIND_FIELDS
        );
    }
    Ok(field)
}

pub fn top(ctx: &ReadCtx, args: &[&str], out: &mut impl Write) -> Result<()> {
    let (fmt, args) = take_format(ctx.format, args);
    let field = read_field("top", &args)?;
    let n: usize = args.get(1).map(|s| s.parse()).transpose()?.unwrap_or(10);
    let orgs = ctx.sim.organisms();
    // Evaluate the requested field once, including spatial readiness checks.
    let mut rows: Vec<_> = orgs
        .iter()
        .map(|o| (o, inspect_ext::org_field(ctx, o, field)))
        .collect();
    rows.sort_unstable_by(|(a, x), (b, y)| y.total_cmp(x).then_with(|| a.id.cmp(&b.id)));
    if fmt.is_json() {
        let rows: Vec<_> = rows.iter().take(n).map(|(o, value)| {
            json!({ "id": o.id, "value": value, "position": o.position, "generation": o.generation,
                "energy": o.energy, "age": o.age_turns, "consumptions": o.consumptions_count,
                "reproductions": o.reproductions_count, "last_action": o.last_action_taken })
        }).collect();
        return writeln!(out, "{}", json!({"field": field, "rows": rows})).map_err(Into::into);
    }
    writeln!(out, "top {n} by {field}:")?;
    for (o, value) in rows.iter().take(n) {
        writeln!(
            out,
            "  id={:<6} {field}={:<12.3} energy={:.1} age={} gen={} consum={} repro={} last={:?}",
            o.id.0,
            value,
            o.energy,
            o.age_turns,
            o.generation,
            o.consumptions_count,
            o.reproductions_count,
            o.last_action_taken
        )?;
    }
    Ok(())
}

pub fn hist(ctx: &ReadCtx, args: &[&str], out: &mut impl Write) -> Result<()> {
    let (fmt, args) = take_format(ctx.format, args);
    let field = read_field("hist", &args)?;
    let vals: Vec<_> = ctx
        .sim
        .organisms()
        .iter()
        .map(|o| inspect_ext::org_field(ctx, o, field))
        .collect();
    if vals.is_empty() {
        if fmt.is_json() {
            writeln!(out, "{}", json!({"field": field, "n": 0, "bins": []}))?;
        } else {
            writeln!(out, "(no organisms)")?;
        }
        return Ok(());
    }
    let min = vals.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let bins = if min == max { 1 } else { 10 };
    let width = ((max - min) / bins as f64).max(f64::MIN_POSITIVE);
    let mut counts = vec![0u64; bins];
    for v in &vals {
        let b = (((v - min) / width) as usize).min(bins - 1);
        counts[b] += 1;
    }
    if fmt.is_json() {
        let rows: Vec<_> = counts
            .iter()
            .enumerate()
            .map(|(i, &count)| {
                let lo = min + i as f64 * width;
                let hi = if i + 1 == bins {
                    max
                } else {
                    min + (i + 1) as f64 * width
                };
                json!({"lo": lo, "hi": hi, "count": count})
            })
            .collect();
        return writeln!(
            out,
            "{}",
            json!({"field": field, "n": vals.len(), "bins": rows})
        )
        .map_err(Into::into);
    }
    let peak = counts.iter().copied().max().unwrap_or(1).max(1);
    writeln!(out, "{field} histogram ({} organisms):", vals.len())?;
    for (i, c) in counts.iter().enumerate() {
        let lo = min + i as f64 * width;
        let hi = if i + 1 == bins { max } else { lo + width };
        let end = if i + 1 == bins { "]" } else { ")" };
        let bar = "#".repeat((c * 40 / peak) as usize);
        writeln!(out, "  [{lo:>9.1}, {hi:>9.1}{end} {c:>8} {bar}")?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Shared read helpers
// ---------------------------------------------------------------------------

/// One shared rendering for state, watch and scorecard.
pub fn scorecard_value(p: &Scorecard, n_intervals: usize, partial: bool) -> serde_json::Value {
    let mut value = json!(p);
    value["intervals"] = json!(n_intervals);
    value["partial"] = json!(partial);
    value
}

/// Plant/corpse counts and total food energy across the world.
pub fn food_summary(sim: &Simulation) -> (u64, u64, f64) {
    let mut plants = 0u64;
    let mut corpses = 0u64;
    let mut energy = 0f64;
    for f in sim.foods() {
        match f.kind {
            types::FoodKind::Plant => plants += 1,
            types::FoodKind::Corpse => corpses += 1,
        }
        energy += f.energy as f64;
    }
    (plants, corpses, energy)
}
