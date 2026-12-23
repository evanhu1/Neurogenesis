use crate::dashboards::{history, lineage_view};
use crate::ecology::eco_view;
use crate::output::{num, opt, table, write_json, Stats};
use crate::scorecard::scorecard_view;
use crate::ReadCtx;
use anyhow::Result;
use kernel::{list_settings, Universe as _};
use serde_json::{json, Value};
use std::io::Write;
use universe::parts::Environment as _;
use universe::{Neurogenesis, OrganismState, Settings};

const HISTORY_ROWS: u64 = 10;

type Reading = (&'static str, fn(&OrganismState) -> f64);
const READINGS: [Reading; 4] = [
    ("energy", |o| o.energy.into()),
    ("health", |o| o.life.health.into()),
    ("age", |o| o.age_turns as f64),
    ("generation", |o| o.generation as f64),
];

pub fn changed_settings(settings: &Settings) -> Result<Vec<(String, Value, Value)>> {
    let default = list_settings(&Settings::default())?;
    let pairs = list_settings(settings)?.into_iter().zip(default);
    let changed = pairs.filter(|((_, value), (_, default))| value != default);
    Ok(changed
        .map(|((name, value), (_, default))| (name, value, default))
        .collect())
}

pub fn show(ctx: &ReadCtx, out: &mut impl Write) -> Result<()> {
    let sim = ctx.sim;
    let settings = changed_settings(sim.settings())?;
    let readings = READINGS.map(|(name, read)| {
        let stats = Stats::of(sim.organisms().iter().map(read));
        (name, stats)
    });
    let new_kinds = ctx.kinds().ok().map(|kinds| kinds.found.len());
    let regrowing = sim.universe().environment().regrowing();
    let eco = eco_view(ctx);
    let scorecard = scorecard_view(ctx);
    let lineage = lineage_view(ctx);
    let changes = &ctx.recorder.changes;
    if ctx.format.is_json() {
        let settings = settings.into_iter().map(|(name, value, _)| (name, value));
        let readings = readings
            .into_iter()
            .map(|(name, stats)| (name.to_owned(), json!(stats)));
        return write_json(
            out,
            json!({
                "universe": Neurogenesis::NAME,
                "seed": sim.seed(),
                "turn": sim.turn(),
                "width": Neurogenesis::width(sim.settings()),
                "changed_settings": settings.collect::<serde_json::Map<_, _>>(),
                "later_changes": changes,
                "organisms": readings.collect::<serde_json::Map<_, _>>(),
                "regrowing": regrowing,
                "new_kinds": new_kinds,
                "eco": eco,
                "scorecard": scorecard,
                "lineage": lineage,
            }),
        );
    }

    writeln!(
        out,
        "{} seed {}, turn {}, width {}",
        Neurogenesis::NAME,
        sim.seed(),
        sim.turn(),
        Neurogenesis::width(sim.settings())
    )?;
    for (name, value, default) in settings {
        writeln!(out, "  {name} = {value} (default {default})")?;
    }
    for (turn, change) in changes {
        writeln!(out, "  changed at turn {turn}: {change}")?;
    }
    let census = &eco.census;
    let food = &census.food;
    writeln!(
        out,
        "\n{} alive, {} of them founders. {} plants, {} regrowing, {} corpses, {} food energy",
        census.population,
        census.population - census.descendants,
        food.plants,
        regrowing,
        food.corpses,
        num(food.total_energy.round())
    )?;
    let mut header = vec![""];
    header.extend(Stats::COLUMNS);
    let rows: Vec<_> = readings
        .iter()
        .filter_map(|(name, stats)| {
            let mut row = vec![(*name).to_owned()];
            row.extend((*stats)?.cells());
            Some(row)
        })
        .collect();
    table(out, &header, &rows)?;

    if let Some(trajectory) = &eco.trajectory {
        writeln!(out, "\nhistory: births onward are counts per turn")?;
        history(ctx, None, None, HISTORY_ROWS, out)?;
        let deaths = &trajectory.deaths_by_cause;
        let share = |count: u64| num((100.0 * count as f64 / deaths.total.max(1) as f64).round());
        writeln!(
            out,
            "\n{} deaths: {}% killed, {}% starved, {}% of age",
            deaths.total,
            share(deaths.predation),
            share(deaths.starvation),
            share(deaths.age)
        )?;
        let card = &scorecard.report.scorecard;
        let outcomes = &card.outcomes;
        writeln!(
            out,
            "turns {} to {}, per organism-turn: {} plants, {} prey, {} carrion\n\
         attacked {} of the times prey was in reach; {} of young reached age {}",
            card.window_start_tick,
            card.window_end_tick,
            opt(outcomes.plant_consumption_rate),
            opt(outcomes.prey_consumption_rate),
            opt(outcomes.carrion_consumption_rate),
            opt(outcomes.attack_opportunity_rate),
            opt(outcomes.offspring_survival_rate),
            card.survival_age
        )?;
    } else {
        writeln!(out, "\nno history recorded")?;
    }
    if let Some(age) = lineage.generation_time {
        writeln!(out, "mean parent age at birth {}", num(age))?;
    }
    let lines: Vec<_> = lineage
        .lineages
        .top
        .iter()
        .map(|line| format!("{} {:.0}%", line.species_id, line.pct))
        .collect();
    writeln!(
        out,
        "{} founder lines left: {}",
        lineage.lineages.distinct,
        lines.join(", ")
    )?;
    if let Some(count) = new_kinds {
        writeln!(out, "{count} new kinds (see `kinds`)")?;
    }
    Ok(())
}
