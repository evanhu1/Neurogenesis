use crate::run_output_path;
use anyhow::{anyhow, bail, Result};
use config::{WorldConfig, WorldConfigSource};
use metrics::{ingest_tick, register_founders, IntervalSeries, Ledger, Rate, Scorecard, RATES};
use serde::Serialize;
use serde_json::json;
use std::collections::BTreeMap;
use std::io::Write;
use std::sync::Mutex;
use world_sim::Simulation;

type Run = Result<Scorecard, String>;

pub fn run_sweep(args: &[&str], out_dir: &str, out: &mut impl Write) -> Result<()> {
    let mut grid: Vec<(String, Vec<String>)> = Vec::new();
    let mut seeds: Vec<u64> = Vec::new();
    let mut to: Option<u64> = None;
    let mut config_path = config::CANONICAL_WORLD_CONFIG_PATH.to_string();
    let mut report_every: u64 = views::DEFAULT_REPORT_EVERY;
    let mut baseline: Option<Vec<(String, String)>> = None;
    let mut threads: u32 = 1;
    let mut jobs_cap: Option<usize> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--grid" => {
                i += 1;
                while i < args.len() && !args[i].starts_with("--") {
                    let (k, vlist) = args[i]
                        .split_once('=')
                        .ok_or_else(|| anyhow!("--grid wants KEY=v1,v2 (got `{}`)", args[i]))?;
                    let values: Vec<String> =
                        vlist.split(',').map(|s| s.trim().to_string()).collect();
                    if values.iter().any(|v| v.is_empty()) {
                        bail!("--grid `{k}` has an empty value");
                    }
                    let key = k.trim().to_string();
                    if grid.iter().any(|(existing, _)| *existing == key) {
                        bail!("--grid key `{key}` given twice");
                    }
                    grid.push((key, values));
                    i += 1;
                }
            }
            "--seeds" => {
                let spec = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("--seeds needs a list"))?;
                for s in spec.split(',') {
                    seeds.push(s.trim().parse().map_err(|_| anyhow!("bad seed `{s}`"))?);
                }
                i += 2;
            }
            "--to" => {
                to = Some(
                    args.get(i + 1)
                        .ok_or_else(|| anyhow!("--to needs a tick"))?
                        .parse()?,
                );
                i += 2;
            }
            "--config" => {
                config_path = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("--config needs a path"))?
                    .to_string();
                i += 2;
            }
            "--report-every" => {
                report_every = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("--report-every needs a value"))?
                    .parse()?;
                if report_every == 0 {
                    bail!("--report-every must be >= 1");
                }
                i += 2;
            }
            "--baseline" => {
                let spec = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("--baseline needs KEY=v[,KEY2=v]"))?;
                baseline = Some(parse_overrides(spec)?);
                i += 2;
            }
            "--threads" => {
                threads = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("--threads needs a value"))?
                    .parse()?;
                if threads == 0 {
                    bail!("--threads must be >= 1");
                }
                i += 2;
            }
            "--jobs" => {
                jobs_cap = Some(
                    args.get(i + 1)
                        .ok_or_else(|| anyhow!("--jobs needs a value"))?
                        .parse()?,
                );
                i += 2;
            }
            "--json" | "--text" => i += 1,
            other => bail!("unknown sweep arg `{other}`"),
        }
    }

    if grid.is_empty() {
        bail!("sweep needs --grid KEY=v1,v2 [KEY2=...]");
    }
    if seeds.is_empty() {
        bail!("sweep needs --seeds N[,N...]");
    }
    let to = to.ok_or_else(|| anyhow!("sweep needs --to TICK"))?;

    let source = WorldConfigSource::read(&config_path)?;

    let cells = cartesian(&grid);
    let baseline_idx = match baseline.as_ref() {
        Some(b) => cells
            .iter()
            .position(|c| same_overrides(c, b))
            .ok_or_else(|| anyhow!("--baseline {:?} matches no cell in the grid", b))?,
        None => 0,
    };

    let total_jobs = cells
        .len()
        .checked_mul(seeds.len())
        .ok_or_else(|| anyhow!("too many sweep runs"))?;
    let workers = jobs_cap
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
        })
        .clamp(1, total_jobs);
    writeln!(
        out,
        "sweep: {} cells × {} seeds = {total_jobs} runs to tick {to}, {workers} parallel (threads/run={threads})…",
        cells.len(),
        seeds.len(),
    )?;
    out.flush()?;

    let configs: Vec<_> = cells
        .iter()
        .map(|overrides| {
            source
                .resolve(overrides)
                .map(|mut config| {
                    config.intent_parallel_threads = threads;
                    config
                })
                .map_err(|e| e.to_string())
        })
        .collect();
    let outcomes = run_grid(&configs, &seeds, to, report_every, workers);
    let summaries = summarize(&cells, &outcomes, seeds.len(), baseline_idx);
    let mut runs = Vec::new();
    let mut errors = Vec::new();
    for (summary, results) in summaries.iter().zip(outcomes.chunks_exact(seeds.len())) {
        for (seed, result) in seeds.iter().zip(results) {
            match result {
                Ok(card) => runs
                    .push(json!({"overrides": summary.overrides, "seed": seed, "scorecard": card})),
                Err(error) => {
                    errors.push(json!({"cell": summary.overrides, "seed": seed, "error": error}))
                }
            }
        }
    }
    let result = json!({
        "mode": "sweep",
        "config": config_path,
        "to": to,
        "seeds": seeds,
        "baseline": summaries[baseline_idx].overrides,
        "cells": summaries,
        "runs": runs,
        "errors": errors,
    });
    let path = run_output_path(out_dir, "sweep")?;
    let file = std::fs::File::create(&path).map_err(|e| anyhow!("writing {path:?}: {e}"))?;
    serde_json::to_writer_pretty(file, &result)?;

    writeln!(
        out,
        "{}",
        json!({ "wrote": path.to_string_lossy(), "runs": total_jobs })
    )?;
    print_table(out, &summaries)
}

fn run_grid(
    configs: &[Result<WorldConfig, String>],
    seeds: &[u64],
    to: u64,
    report_every: u64,
    workers: usize,
) -> Vec<Run> {
    let mut slots = vec![None; configs.len() * seeds.len()];
    let queue = Mutex::new(slots.iter_mut().enumerate());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let Some((index, slot)) = queue.lock().unwrap().next() else {
                    break;
                };
                let seed = seeds[index % seeds.len()];
                let config = configs[index / seeds.len()].clone();
                *slot = Some(config.and_then(|c| run_cell_seed(c, seed, to, report_every)));
            });
        }
    });
    slots
        .into_iter()
        .map(|slot| slot.expect("sweep worker did not finish"))
        .collect()
}

fn run_cell_seed(config: WorldConfig, seed: u64, to: u64, report_every: u64) -> Run {
    let mut sim = Simulation::new(config, seed).map_err(|e| e.to_string())?;
    let mut ledger = Ledger::new();
    register_founders(&mut ledger, sim.organisms());
    let mut history = IntervalSeries::new(report_every);
    for _ in 0..to {
        let delta = sim.tick();
        ingest_tick(
            &mut ledger,
            &mut history,
            &delta,
            sim.action_records(),
            sim.foods().len(),
        );
    }
    Ok(history.scorecard())
}

fn cartesian(grid: &[(String, Vec<String>)]) -> Vec<Vec<(String, String)>> {
    let mut out: Vec<Vec<(String, String)>> = vec![Vec::new()];
    for (key, values) in grid {
        let mut next = Vec::with_capacity(out.len() * values.len());
        for base in &out {
            for v in values {
                let mut row = base.clone();
                row.push((key.clone(), v.clone()));
                next.push(row);
            }
        }
        out = next;
    }
    out
}

fn parse_overrides(spec: &str) -> Result<Vec<(String, String)>> {
    spec.split(',')
        .map(|kv| {
            config::parse_setting(kv)
                .ok_or_else(|| anyhow!("override wants KEY=value (got `{kv}`)"))
        })
        .collect()
}

fn same_overrides(a: &[(String, String)], b: &[(String, String)]) -> bool {
    a.len() == b.len()
        && b.iter()
            .all(|(k, v)| a.iter().any(|(ak, av)| ak == k && av == v))
}

#[derive(Serialize)]
struct Aggregate {
    mean: Option<f64>,
    min: Option<f64>,
    max: Option<f64>,
    n: usize,
}

fn aggregate(runs: &[Run], rate: Rate) -> Aggregate {
    let values = runs
        .iter()
        .flatten()
        .filter_map(|card| rate(&card.outcomes))
        .filter(|v| v.is_finite());
    let mut sum = 0.0;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    let mut n = 0;
    for value in values {
        n += 1;
        sum += value;
        min = min.min(value);
        max = max.max(value);
    }
    Aggregate {
        mean: (n > 0).then(|| sum / n as f64),
        min: (n > 0).then_some(min),
        max: (n > 0).then_some(max),
        n,
    }
}

#[derive(Serialize)]
struct Cell<'a> {
    overrides: BTreeMap<&'a str, &'a str>,
    is_baseline: bool,
    metrics: BTreeMap<&'static str, Aggregate>,
    delta_vs_baseline: BTreeMap<&'static str, f64>,
}

fn summarize<'a>(
    cells: &'a [Vec<(String, String)>],
    runs: &[Run],
    seed_count: usize,
    baseline_idx: usize,
) -> Vec<Cell<'a>> {
    let mut summaries: Vec<_> = cells
        .iter()
        .zip(runs.chunks_exact(seed_count))
        .enumerate()
        .map(|(idx, (overrides, results))| Cell {
            overrides: overrides
                .iter()
                .map(|(key, value)| (key.as_str(), value.as_str()))
                .collect(),
            is_baseline: idx == baseline_idx,
            metrics: RATES
                .iter()
                .map(|&(key, rate)| (key, aggregate(results, rate)))
                .collect(),
            delta_vs_baseline: BTreeMap::new(),
        })
        .collect();

    for (name, _) in RATES {
        if let Some(baseline) = summaries[baseline_idx].metrics[name].mean {
            for cell in &mut summaries {
                if let Some(mean) = cell.metrics[name].mean {
                    cell.delta_vs_baseline.insert(name, mean - baseline);
                }
            }
        }
    }
    summaries
}

fn print_table(out: &mut impl Write, cells: &[Cell]) -> Result<()> {
    writeln!(
        out,
        "{:<32} {:>9} {:>9} {:>9} {:>9} {:>9} {:>12}",
        "cell", "plant", "prey", "carrion", "attack", "survival", "Δplant_rate"
    )?;
    for cell in cells {
        let label = cell
            .overrides
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(",");
        let star = if cell.is_baseline { "*" } else { " " };
        write!(out, "{star}{label:<31}")?;
        for (name, _) in RATES {
            write!(
                out,
                " {:>9}",
                views::output::opt(cell.metrics[name].mean, 4)
            )?;
        }
        let delta = cell
            .delta_vs_baseline
            .get("plant_consumption_rate")
            .map(|x| format!("{x:+.4}"))
            .unwrap_or_else(|| "—".into());
        writeln!(out, " {delta:>12}")?;
    }
    Ok(())
}
