use crate::output::{downsample, opt, sparkline, write_json, Stats};
use crate::ReadCtx;
use anyhow::{anyhow, Result};
use metrics::{EcoSample, RATES};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::Write;

#[derive(Serialize)]
struct LineageView {
    population: usize,
    generation: GenerationDistribution,
    lineages: FounderLineages,
    generation_time: Option<f64>,
}

#[derive(Serialize)]
struct GenerationDistribution {
    stats: Option<Stats>,
    histogram: Vec<u64>,
}

#[derive(Serialize)]
struct FounderLineages {
    distinct: usize,
    top: Vec<LineageCount>,
}

#[derive(Serialize)]
struct LineageCount {
    species_id: u64,
    count: u64,
    pct: f64,
}

fn lineage_view(ctx: &ReadCtx) -> LineageView {
    let orgs = ctx.sim.organisms();
    let population = orgs.len();
    let stats = Stats::of(orgs.iter().map(|o| o.generation as f64));
    let max_gen = stats.map_or(0, |s| s.max as usize);
    let mut histogram = vec![0; max_gen + 1];
    let mut species = BTreeMap::new();
    for o in orgs {
        histogram[o.generation as usize] += 1;
        *species.entry(o.species_id.0).or_insert(0u64) += 1;
    }

    let distinct = species.len();
    let mut ranked: Vec<_> = species.into_iter().collect();
    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let top = ranked
        .into_iter()
        .take(8)
        .map(|(species_id, count)| LineageCount {
            species_id,
            count,
            pct: count as f64 / population as f64 * 100.0,
        })
        .collect();
    LineageView {
        population,
        generation: GenerationDistribution { stats, histogram },
        lineages: FounderLineages { distinct, top },
        generation_time: ctx.recorder.and_then(|rec| rec.ledger.generation_time()),
    }
}

pub fn lineage(ctx: &ReadCtx, out: &mut impl Write) -> Result<()> {
    let report = lineage_view(ctx);
    if ctx.format.is_json() {
        return write_json(out, report);
    }

    writeln!(out, "lineage @ population {}:", report.population)?;
    match report.generation.stats {
        Some(s) => writeln!(
            out,
            "  generation: {}  dist {}",
            s.text(),
            sparkline(&downsample(&report.generation.histogram, |&count| count as f64))
        )?,
        None => writeln!(out, "  generation: (no organisms)")?,
    }
    writeln!(
        out,
        "  founder-lineages: {} distinct (diversity)",
        report.lineages.distinct
    )?;
    for row in report.lineages.top {
        writeln!(
            out,
            "    species {:<6} count={:<6} {:5.1}%",
            row.species_id, row.count, row.pct
        )?;
    }
    if let Some(age) = report.generation_time {
        writeln!(out, "  mean parent age at birth = {age:.2} turns")?;
    }
    Ok(())
}

const DEFAULT_SERIES: &str =
    "population,food,plant_consumption_rate,prey_consumption_rate,carrion_consumption_rate";
const INTERVAL_POPULATION: &str = "pop";

type SampleColumn = fn(&EcoSample) -> u32;
const SAMPLE_COLUMNS: &[(&str, SampleColumn)] = &[
    ("population", |x| x.population),
    ("descendants", |x| x.descendants),
    ("food", |x| x.food),
    ("births", |x| x.births),
    ("deaths", |x| x.deaths),
    ("consumptions", |x| x.consumptions),
    ("predations", |x| x.predations),
    ("reproductions", |x| x.reproductions),
];

pub fn timeseries(
    ctx: &ReadCtx,
    columns: Option<&str>,
    last: Option<usize>,
    out: &mut impl Write,
) -> Result<()> {
    let fmt = ctx.format;
    if last == Some(0) {
        return Err(anyhow!("--last must be >= 1"));
    }
    let cols = columns.unwrap_or(DEFAULT_SERIES);

    let rec = ctx
        .recorder
        .ok_or_else(|| anyhow!("advance with recording enabled before reading timeseries"))?;
    if rec.samples.is_empty() {
        return Err(anyhow!("no recorded samples yet; advance the sim first"));
    }

    let n = last.unwrap_or(usize::MAX);
    let samples = &rec.samples[rec.samples.len().saturating_sub(n)..];
    let offset = rec.intervals.interval_count().saturating_sub(n);
    let mut resolved: Vec<(&str, Vec<f64>)> = Vec::new();
    for name in cols.split(',').map(str::trim) {
        let series = if let Some((_, field)) = SAMPLE_COLUMNS.iter().find(|(key, _)| *key == name) {
            samples.iter().map(|row| field(row) as f64).collect()
        } else if name == INTERVAL_POPULATION {
            rec.intervals
                .iter()
                .skip(offset)
                .map(|row| row.pop as f64)
                .collect()
        } else if let Some((_, rate)) = RATES.iter().find(|(key, _)| *key == name) {
            rec.intervals
                .iter()
                .skip(offset)
                .map(|row| rate(&row.outcomes).unwrap_or(f64::NAN))
                .collect()
        } else {
            let names = SAMPLE_COLUMNS
                .iter()
                .map(|(key, _)| *key)
                .chain(RATES.iter().map(|(key, _)| *key))
                .chain([INTERVAL_POPULATION])
                .collect::<Vec<_>>()
                .join(" ");
            return Err(anyhow!("unknown column `{name}`; valid: {names}"));
        };
        resolved.push((name, series));
    }

    if fmt.is_json() {
        let mut obj = serde_json::Map::new();
        for (name, series) in resolved {
            obj.insert(name.to_owned(), json!(series));
        }
        return writeln!(out, "{}", Value::Object(obj)).map_err(Into::into);
    }

    for (name, mut series) in resolved {
        let mut total = 0.0;
        let mut count = 0;
        let mut last_v = None;
        for &v in series.iter().filter(|v| v.is_finite()) {
            total += v;
            count += 1;
            last_v = Some(v);
        }
        if count < series.len() {
            let fill = total / count.max(1) as f64;
            for v in &mut series {
                if !v.is_finite() {
                    *v = fill;
                }
            }
        }
        writeln!(
            out,
            "  {name:<26} {} last={} (n={})",
            sparkline(&downsample(&series, |v| *v)),
            opt(last_v, 4),
            series.len(),
        )?;
    }
    Ok(())
}
