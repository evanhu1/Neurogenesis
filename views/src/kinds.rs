use crate::dashboards::bins;
use crate::genes::{signed, TRAITS};
use crate::output::{num, table, write_json};
use crate::ReadCtx;
use anyhow::Result;
use metrics::{lived_during, LifeRecord, Lives, STOCK};
use serde::Serialize;
use std::collections::BTreeMap;
use std::io::Write;

#[derive(Serialize)]
struct KindsView {
    turn: u64,
    new_kinds: usize,
    kinds: Vec<KindRow>,
    turns: Vec<u64>,
}

#[derive(Serialize)]
struct KindRow {
    kind: u64,
    parent_kind: Option<u64>,
    born: u64,
    births: Option<u64>,
    expected_births: Option<f64>,
    members: u64,
    living: u64,
    plants_per_100_turns: f64,
    prey_per_100_turns: f64,
    changed: BTreeMap<&'static str, f64>,
    living_traits: BTreeMap<&'static str, f64>,
    population: Vec<f64>,
}

#[derive(Default)]
struct Tally {
    members: u64,
    living: u64,
    lifetime: u64,
    plants: u64,
    prey: u64,
    traits: Vec<f64>,
    population: Vec<f64>,
}

const SNAPSHOTS: u64 = 8;

pub(super) fn meals(ctx: &ReadCtx, life: &LifeRecord) -> (u64, u64) {
    match ctx.sim.organism(kernel::OrganismId(life.id)) {
        Some(o) => (
            o.life.plant_consumptions_count,
            o.life.prey_consumptions_count,
        ),
        None => (life.plants, life.prey),
    }
}

pub(super) fn changed(lives: &Lives, life: &LifeRecord) -> BTreeMap<&'static str, f64> {
    let Some(parent) = life.parent else {
        return BTreeMap::new();
    };
    let pairs = lives.traits(life.id).iter().zip(lives.traits(parent));
    TRAITS
        .iter()
        .zip(pairs)
        .filter(|(_, (child, parent))| child != parent)
        .map(|(t, (child, parent))| (t.name, f64::from(*child) - f64::from(*parent)))
        .collect()
}

pub(super) fn changed_text(changed: &BTreeMap<&str, f64>) -> String {
    let changes: Vec<_> = changed
        .iter()
        .map(|(name, value)| format!("{name} {}", signed(*value)))
        .collect();
    changes.join(", ")
}

fn kinds_view(ctx: &ReadCtx) -> Result<KindsView> {
    let lives = ctx.lives()?;
    let kinds = ctx.kinds()?;
    let now = ctx.sim.turn();
    let bins = bins(0..now, SNAPSHOTS);
    let mut tallies: BTreeMap<u64, Tally> = BTreeMap::new();
    for life in lives.iter() {
        let tally = tallies.entry(kinds.of(life.id)).or_default();
        tally.members += 1;
        tally.lifetime += lived_during(&life, &(0..now));
        let (plants, prey) = meals(ctx, &life);
        tally.plants += plants;
        tally.prey += prey;
        tally.population.resize(bins.len(), 0.0);
        for (total, turns) in tally.population.iter_mut().zip(&bins) {
            *total += lived_during(&life, turns) as f64 / (turns.end - turns.start) as f64;
        }
        if life.died.is_none() {
            tally.living += 1;
            tally.traits.resize(TRAITS.len(), 0.0);
            for (total, value) in tally.traits.iter_mut().zip(lives.traits(life.id)) {
                *total += f64::from(*value);
            }
        }
    }
    let rows = tallies.into_iter().map(|(kind, tally)| {
        let found = kinds.found.iter().find(|found| found.founder == kind);
        let founder = found.and_then(|_| lives.get(kind));
        let per_100 = |meals: u64| 100.0 * meals as f64 / tally.lifetime.max(1) as f64;
        let traits = TRAITS.iter().zip(&tally.traits);
        KindRow {
            kind,
            parent_kind: founder.and_then(|life| Some(kinds.of(life.parent?))),
            born: founder.map_or(0, |life| life.born),
            births: found.map(|found| found.births),
            expected_births: found.map(|found| found.expected_births),
            members: tally.members,
            living: tally.living,
            plants_per_100_turns: per_100(tally.plants),
            prey_per_100_turns: per_100(tally.prey),
            changed: founder.map_or_else(BTreeMap::new, |life| changed(lives, &life)),
            living_traits: traits
                .map(|(t, total)| (t.name, total / tally.living as f64))
                .collect(),
            population: tally.population,
        }
    });
    Ok(KindsView {
        turn: now,
        new_kinds: kinds.found.len(),
        kinds: rows.collect(),
        turns: bins.into_iter().map(|turns| turns.end).collect(),
    })
}

pub(super) fn label(kind: u64) -> String {
    if kind == STOCK {
        "stock".into()
    } else {
        kind.to_string()
    }
}

pub fn kinds(ctx: &ReadCtx, out: &mut impl Write) -> Result<()> {
    let view = kinds_view(ctx)?;
    if ctx.format.is_json() {
        return write_json(out, view);
    }
    writeln!(out, "{} new kinds by turn {}", view.new_kinds, view.turn)?;
    let blank = || "-".to_owned();
    let rows: Vec<_> = view
        .kinds
        .iter()
        .map(|row| {
            vec![
                label(row.kind),
                row.parent_kind.map_or_else(blank, label),
                row.born.to_string(),
                row.births.map_or_else(blank, |births| births.to_string()),
                row.expected_births.map_or_else(blank, num),
                row.members.to_string(),
                row.living.to_string(),
                num(row.plants_per_100_turns),
                num(row.prey_per_100_turns),
            ]
        })
        .collect();
    let header = [
        "kind", "from", "born", "births", "expected", "members", "living", "plants", "prey",
    ];
    table(out, &header, &rows)?;
    writeln!(
        out,
        "plants and prey are meals per 100 turns of life. births and expected cover the line that proved the kind."
    )?;

    writeln!(out, "\nmean population of each kind, by turn")?;
    let mut header = vec!["kind".to_owned()];
    header.extend(view.turns.iter().map(u64::to_string));
    let rows: Vec<_> = view
        .kinds
        .iter()
        .map(|row| {
            let counts = row.population.iter().map(|count| format!("{count:.0}"));
            std::iter::once(label(row.kind)).chain(counts).collect()
        })
        .collect();
    table(out, &header, &rows)?;

    writeln!(out, "\nmean traits of living members")?;
    let mut header = vec!["kind"];
    header.extend(TRAITS.iter().map(|t| t.name));
    let living = view.kinds.iter().filter(|row| row.living > 0);
    let rows: Vec<_> = living
        .map(|row| {
            let values = TRAITS.iter().map(|t| num(row.living_traits[t.name]));
            std::iter::once(label(row.kind)).chain(values).collect()
        })
        .collect();
    table(out, &header, &rows)?;

    writeln!(out, "\ntraits the first member changed from its parent")?;
    for row in view.kinds.iter().filter(|row| row.kind != STOCK) {
        let changed = match changed_text(&row.changed) {
            text if text.is_empty() => "none listed; the change is in genes such as weights".into(),
            text => text,
        };
        writeln!(out, "  {}  {changed}", row.kind)?;
    }
    Ok(())
}
