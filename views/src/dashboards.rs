use crate::output::{num, write_json, Stats};
use crate::{ReadCtx, Recorder};
use anyhow::{bail, ensure, Result};
use metrics::{EcoSample, LineageSample, Rate, RATES};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::Write;
use std::ops::Range;

#[derive(Serialize)]
pub(super) struct LineageView {
    population: usize,
    generation: GenerationDistribution,
    pub(super) lineages: FounderLineages,
    pub(super) generation_time: Option<f64>,
    history: Option<LineageTrajectory>,
}

#[derive(Serialize)]
struct LineageTrajectory {
    turns: Vec<u64>,
    population: Vec<u32>,
    series: Vec<LineageSeries>,
}

#[derive(Serialize)]
struct LineageSeries {
    species_id: u64,
    counts: Vec<u32>,
}

const HISTORY_LINEAGES: usize = 24;
const HISTORY_MIN_SHARE: f64 = 0.02;

fn lineage_trajectory(ctx: &ReadCtx) -> Option<LineageTrajectory> {
    let recorded = ctx.recorder.lineages.samples();
    let latest = LineageSample::new(ctx.sim.turn(), ctx.sim.organisms());
    let live = (recorded.last()?.turn < latest.turn).then_some(&latest);
    let samples: Vec<_> = recorded.iter().chain(live).collect();
    let population: Vec<_> = samples.iter().map(|sample| sample.population()).collect();
    let mut peaks = BTreeMap::new();
    for (sample, &total) in samples.iter().zip(&population) {
        for (&id, &count) in &sample.counts {
            let share = f64::from(count) / f64::from(total);
            if share >= HISTORY_MIN_SHARE {
                let peak = peaks.entry(id).or_insert(share);
                *peak = share.max(*peak);
            }
        }
    }
    let mut ranked: Vec<_> = peaks.into_iter().collect();
    ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    ranked.truncate(HISTORY_LINEAGES);
    Some(LineageTrajectory {
        turns: samples.iter().map(|sample| sample.turn).collect(),
        series: ranked
            .into_iter()
            .map(|(species_id, _)| LineageSeries {
                species_id,
                counts: samples
                    .iter()
                    .map(|sample| sample.counts.get(&species_id).copied().unwrap_or(0))
                    .collect(),
            })
            .collect(),
        population,
    })
}

#[derive(Serialize)]
struct GenerationDistribution {
    stats: Option<Stats>,
    histogram: Vec<u64>,
}

#[derive(Serialize)]
pub(super) struct FounderLineages {
    pub(super) distinct: usize,
    pub(super) top: Vec<LineageCount>,
}

#[derive(Serialize)]
pub(super) struct LineageCount {
    pub(super) species_id: u64,
    count: u64,
    pub(super) pct: f64,
}

pub(super) fn lineage_view(ctx: &ReadCtx) -> LineageView {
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
        generation_time: ctx.recorder.ledger.generation_time(),
        history: lineage_trajectory(ctx),
    }
}

pub fn lineage(ctx: &ReadCtx, out: &mut impl Write) -> Result<()> {
    write_json(out, lineage_view(ctx))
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
    ("starvations", |x| x.starvations),
    ("age_deaths", |x| x.age_deaths),
    ("consumptions", |x| x.consumptions),
    ("predations", |x| x.predations),
    ("reproductions", |x| x.reproductions),
    ("plant_meals", |x| x.plant_meals),
    ("prey_meals", |x| x.prey_meals),
];

pub fn column_names() -> String {
    let samples = SAMPLE_COLUMNS.iter().map(|(key, _)| *key);
    let names: Vec<_> = samples
        .chain(RATES.iter().map(|(key, _)| *key))
        .chain([INTERVAL_POPULATION])
        .collect();
    names.join(" ")
}

enum Column {
    Sample(SampleColumn),
    Rate(Rate),
    Population,
}

impl Column {
    fn parse(name: &str) -> Result<Self> {
        if let Some((_, read)) = SAMPLE_COLUMNS.iter().find(|(key, _)| *key == name) {
            return Ok(Self::Sample(*read));
        }
        if let Some((_, rate)) = RATES.iter().find(|(key, _)| *key == name) {
            return Ok(Self::Rate(*rate));
        }
        if name == INTERVAL_POPULATION {
            return Ok(Self::Population);
        }
        bail!("unknown column `{name}`; valid: {}", column_names())
    }

    fn values(&self, rec: &Recorder) -> Vec<(u64, f64)> {
        let intervals = rec.intervals.iter();
        match self {
            Self::Sample(read) => (rec.started_turn + 1..)
                .zip(&rec.samples)
                .map(|(turn, row)| (turn, f64::from(read(row))))
                .collect(),
            Self::Rate(rate) => intervals
                .map(|row| (row.tick, rate(&row.outcomes).unwrap_or(f64::NAN)))
                .collect(),
            Self::Population => intervals
                .map(|row| (row.tick, f64::from(row.pop)))
                .collect(),
        }
    }
}

pub fn timeseries(
    ctx: &ReadCtx,
    columns: Option<&str>,
    last: Option<usize>,
    out: &mut impl Write,
) -> Result<()> {
    ensure!(last != Some(0), "last must be at least 1");
    let mut series = serde_json::Map::new();
    for name in columns.unwrap_or(DEFAULT_SERIES).split(',').map(str::trim) {
        let values = Column::parse(name)?.values(ctx.recorder);
        let skip = values.len().saturating_sub(last.unwrap_or(usize::MAX));
        let values: Vec<_> = values[skip..].iter().map(|(_, value)| value).collect();
        series.insert(name.to_owned(), json!(values));
    }
    write_json(out, Value::Object(series))
}

const HISTORY_COLUMNS: &str =
    "population,food,births,deaths,starvations,age_deaths,predations,plant_meals,prey_meals";
const SHORT_NAMES: [(&str, &str); 8] = [
    ("starvations", "starved"),
    ("age_deaths", "aged"),
    ("predations", "killed"),
    ("plant_consumption_rate", "plant_rate"),
    ("prey_consumption_rate", "prey_rate"),
    ("carrion_consumption_rate", "carrion_rate"),
    ("attack_opportunity_rate", "attack_rate"),
    ("offspring_survival_rate", "survival"),
];

pub struct HistoryTable {
    columns: Vec<(String, Column)>,
}

impl HistoryTable {
    pub fn new(columns: Option<&str>) -> Result<Self> {
        let names = columns.unwrap_or(HISTORY_COLUMNS).split(',').map(str::trim);
        let columns = names
            .map(|name| Ok((name.to_owned(), Column::parse(name)?)))
            .collect::<Result<_>>()?;
        Ok(Self { columns })
    }

    pub fn header(&self, out: &mut impl Write) -> Result<()> {
        write!(out, "{:>8}", "turn")?;
        for (name, _) in &self.columns {
            write!(out, " {:>12}", short_name(name))?;
        }
        writeln!(out).map_err(Into::into)
    }

    pub fn row(&self, ctx: &ReadCtx, turns: Range<u64>, out: &mut impl Write) -> Result<()> {
        write!(out, "{:>8}", turns.end)?;
        for value in self.means(ctx, &[turns]).remove(0) {
            write!(out, " {:>12}", num(value))?;
        }
        writeln!(out).map_err(Into::into)
    }

    fn means(&self, ctx: &ReadCtx, bins: &[Range<u64>]) -> Vec<Vec<f64>> {
        let columns: Vec<_> = self
            .columns
            .iter()
            .map(|(_, column)| column.values(ctx.recorder))
            .collect();
        let mean = |values: &[(u64, f64)], turns: &Range<u64>| {
            let start = values.partition_point(|(turn, _)| *turn <= turns.start);
            let end = values.partition_point(|(turn, _)| *turn <= turns.end);
            let finite = values[start..end].iter().map(|(_, value)| *value);
            let finite: Vec<_> = finite.filter(|value| value.is_finite()).collect();
            finite.iter().sum::<f64>() / finite.len() as f64
        };
        bins.iter()
            .map(|turns| columns.iter().map(|values| mean(values, turns)).collect())
            .collect()
    }
}

fn short_name(name: &str) -> &str {
    let short = SHORT_NAMES.iter().find(|(long, _)| *long == name);
    short.map_or(name, |(_, short)| short)
}

pub(super) fn bins(turns: Range<u64>, rows: u64) -> Vec<Range<u64>> {
    let length = turns.end.saturating_sub(turns.start);
    let rows = rows.min(length);
    let edge = |row: u64| turns.start + length * row / rows;
    (0..rows).map(|row| edge(row)..edge(row + 1)).collect()
}

pub fn history(
    ctx: &ReadCtx,
    columns: Option<&str>,
    from: Option<u64>,
    rows: u64,
    out: &mut impl Write,
) -> Result<()> {
    let table = HistoryTable::new(columns)?;
    let start = from.unwrap_or(0).max(ctx.recorder.started_turn);
    let bins = bins(start..ctx.sim.turn(), rows);
    if ctx.format.is_json() {
        let means = table.means(ctx, &bins);
        let rows = bins.iter().zip(means).map(|(turns, means)| {
            let names = table.columns.iter().map(|(name, _)| name.clone());
            let mut row: serde_json::Map<_, _> =
                names.zip(means.into_iter().map(Value::from)).collect();
            row.insert("turn".into(), turns.end.into());
            row
        });
        return write_json(out, rows.collect::<Vec<_>>());
    }
    table.header(out)?;
    for turns in bins {
        table.row(ctx, turns, out)?;
    }
    Ok(())
}
