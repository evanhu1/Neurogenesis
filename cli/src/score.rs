use crate::program::Program;
use crate::records::{self, describe, short, Changes, Mean, Record};
use crate::{built_program, setting, variant};
use anyhow::{anyhow, bail, ensure, Context, Result};
use clap::Args;
use kernel::{resolve_settings, rollout};
use metrics::{ingest_tick, register_founders, variety, IntervalSeries, Ledger, RATES};
use serde_json::json;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::Instant;
use universe::{Settings, Simulation};
use views::output::{num, table, Format};

const RATE_WINDOWS: u64 = 10;

const HELP: &str = "\
Richness is the new kinds of life that a world breeds, averaged over seeds. A mutant founds a new
kind when its line has far more children per life than relatives born at the same time and place.

  se            standard error of the mean before it
  change        difference from the first row on the same seeds. Trust it when it is two or three
                standard errors or more, and holds on fresh seeds
  up, down      seeds that rose and fell
  late          new kinds founded in the second half of the run: none, once evolution has stalled
  variety       equal, distinct ways to smell and eat that would be as varied as the living
  alive         final population
  water, prey   energy taken from each per organism-turn, over the last tenth of the run
  survival      share of young alive at age 100

Runs are logged, so asking again only runs what is missing, and an interrupted score resumes.
A change to the kernel or metrics makes old scores unusable, and they run again.
--vs builds the other universe with the current kernel and CLI.";

#[derive(Args)]
#[command(after_help = HELP)]
pub struct Score {
    #[arg(long, default_value = "1-8", help = "Such as 1-8 or 3,5,10-12")]
    seeds: String,
    #[arg(long, default_value_t = 6000, value_name = "TURNS", help = "Length of each run", value_parser = clap::value_parser!(u64).range(1..))]
    to: u64,
    #[arg(long, value_name = "KEY=VALUE", value_parser = setting, help = "Override a setting everywhere; repeatable")]
    set: Vec<(String, String)>,
    #[arg(long, value_name = "KEY=V1,V2", value_parser = setting, help = "Compare values of a setting; repeat for a grid")]
    grid: Vec<(String, String)>,
    #[arg(
        long,
        value_name = "PROGRAM",
        help = "Compare with another program: a Git revision or an ID from `log`"
    )]
    vs: Option<String>,
    #[arg(long, help = "What you changed, kept in the log")]
    note: Option<String>,
    #[arg(long, help = "Runs at once; each uses one thread")]
    jobs: Option<usize>,
    #[arg(long, default_value_os_t = records::default_folder(), help = "Folder holding the log and scored programs")]
    records: PathBuf,
}

struct Cell {
    settings: Settings,
    changes: Changes,
}

struct Row {
    label: String,
    runs: Vec<Record>,
    baseline: usize,
}

pub fn run(score: &Score, format: Format, out: &mut impl Write) -> Result<()> {
    let clock = Instant::now();
    let program = built_program();
    let seeds = parse_seeds(&score.seeds)?;
    let cells = cells(score)?;
    let folder = &score.records;
    records::keep_source(folder, &program)?;

    let mut programs = Vec::new();
    if let Some(name) = &score.vs {
        let id = variant::resolve(folder, name)?;
        ensure!(
            id != program.id,
            "{name} holds this same program, {}",
            short(&id)
        );
        if !missing(folder, &id, &program.judge, score.to, &cells, &seeds)?.is_empty() {
            let binary = variant::build(folder, &id, &program.judge)?;
            score_elsewhere(&binary, score)?;
        }
        programs.push((name.as_str(), id));
    }
    programs.push(("this", program.id.clone()));

    let todo = missing(
        folder,
        &program.id,
        &program.judge,
        score.to,
        &cells,
        &seeds,
    )?;
    run_all(score, &program, &cells, &todo)?;

    let log = records::read(folder)?;
    let mut rows = Vec::new();
    for (index, (name, id)) in programs.iter().enumerate() {
        for (column, cell) in cells.iter().enumerate() {
            let runs = seeds.iter().map(|&seed| {
                let found = find(&log, id, &program.judge, score.to, &cell.changes, seed);
                found.cloned().context("a finished run is not in the log")
            });
            let settings = describe(&cell.changes);
            rows.push(Row {
                label: if programs.len() > 1 {
                    format!("{name} {settings}")
                } else {
                    settings
                },
                runs: runs.collect::<Result<_>>()?,
                baseline: if index == 0 { 0 } else { column },
            });
        }
    }
    if format.is_json() {
        return print_json(&rows, &program, score.to, out);
    }
    let reused = cells.len() * seeds.len() - todo.len();
    writeln!(
        out,
        "program {}, {} bytes, {} turns. Ran {}, reused {reused}, {:.1}s",
        short(&program.id),
        program.bytes,
        score.to,
        todo.len(),
        clock.elapsed().as_secs_f64()
    )?;
    if score.vs.is_some() {
        let (name, id) = &programs[0];
        let bytes = rows[0].runs[0].bytes;
        let change = program.bytes as i64 - bytes as i64;
        writeln!(
            out,
            "{name} is program {}, {bytes} bytes; this one is {change:+} bytes",
            short(id)
        )?;
    }
    print_rows(&rows, &seeds, out)
}

fn parse_seeds(text: &str) -> Result<Vec<u64>> {
    let number = |text: &str| {
        let number = text.trim().parse::<u64>();
        number.map_err(|_| anyhow!("bad seeds `{text}`; use a list such as 1-8,12"))
    };
    let mut seeds = Vec::new();
    for part in text.split(',') {
        match part.split_once('-') {
            Some((first, last)) => seeds.extend(number(first)?..=number(last)?),
            None => seeds.push(number(part)?),
        }
    }
    seeds.sort_unstable();
    seeds.dedup();
    ensure!(!seeds.is_empty(), "no seeds in `{text}`");
    Ok(seeds)
}

fn cells(score: &Score) -> Result<Vec<Cell>> {
    let mut combinations = vec![score.set.clone()];
    for (key, values) in &score.grid {
        combinations = combinations
            .iter()
            .flat_map(|base| {
                values.split(',').map(|value| {
                    let mut sets = base.clone();
                    sets.push((key.clone(), value.trim().to_owned()));
                    sets
                })
            })
            .collect();
    }
    let cells = combinations.iter().map(|sets| {
        let settings: Settings = resolve_settings(sets)?;
        Simulation::new(settings.clone(), 1)?;
        let changes = views::changed_settings(&settings)?;
        let changes = changes.into_iter().map(|(name, value, _)| (name, value));
        Ok(Cell {
            settings,
            changes: changes.collect(),
        })
    });
    cells.collect()
}

fn find<'a>(
    log: &'a [Record],
    program: &str,
    judge: &str,
    turns: u64,
    changes: &Changes,
    seed: u64,
) -> Option<&'a Record> {
    log.iter().find(|run| {
        run.seed == seed
            && run.turns == turns
            && run.program == program
            && run.judge == judge
            && run.settings == *changes
    })
}

fn missing(
    folder: &Path,
    program: &str,
    judge: &str,
    turns: u64,
    cells: &[Cell],
    seeds: &[u64],
) -> Result<Vec<(usize, u64)>> {
    let log = records::read(folder)?;
    let mut todo = Vec::new();
    for &seed in seeds {
        for (index, cell) in cells.iter().enumerate() {
            if find(&log, program, judge, turns, &cell.changes, seed).is_none() {
                todo.push((index, seed));
            }
        }
    }
    Ok(todo)
}

fn score_elsewhere(binary: &Path, score: &Score) -> Result<()> {
    let mut command = Command::new(binary);
    command.args(["score", "--json", "--seeds", &score.seeds]);
    command.arg("--to").arg(score.to.to_string());
    command
        .arg("--records")
        .arg(std::path::absolute(&score.records)?);
    if let Some(jobs) = score.jobs {
        command.arg("--jobs").arg(jobs.to_string());
    }
    for (flag, sets) in [("--set", &score.set), ("--grid", &score.grid)] {
        for (key, value) in sets {
            command.arg(flag).arg(format!("{key}={value}"));
        }
    }
    let output = command.output()?;
    if !output.status.success() {
        bail!(
            "the other program failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    Ok(())
}

fn run_all(score: &Score, program: &Program, cells: &[Cell], todo: &[(usize, u64)]) -> Result<()> {
    let commit = records::commit();
    let cores = std::thread::available_parallelism().map_or(1, |cores| cores.get());
    let jobs = score.jobs.unwrap_or(cores);
    let queue = Mutex::new(todo.iter());
    let work = || -> Result<()> {
        loop {
            let next = queue.lock().unwrap().next();
            let Some(&(cell, seed)) = next else {
                return Ok(());
            };
            let record = one_run(score, program, &commit, &cells[cell], seed)?;
            let _turn = queue.lock().unwrap();
            records::append(&score.records, &record)?;
        }
    };
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..jobs.clamp(1, todo.len().max(1)))
            .map(|_| scope.spawn(work))
            .collect();
        workers
            .into_iter()
            .try_for_each(|worker| worker.join().expect("score worker"))
    })
}

fn one_run(
    score: &Score,
    program: &Program,
    commit: &str,
    cell: &Cell,
    seed: u64,
) -> Result<Record> {
    let mut ledger = Ledger::new();
    let mut intervals = IntervalSeries::new(score.to.div_ceil(RATE_WINDOWS));
    let world = Simulation::new(cell.settings.clone(), seed)?;
    register_founders(&mut ledger, world.organisms());
    let mut ways = 0.0;
    let run = rollout(world, score.to, |sim, delta| {
        let organisms = sim.organisms();
        if sim.turn() == score.to {
            ways = variety(organisms);
        }
        ingest_tick(&mut ledger, &mut intervals, None, delta, organisms);
    });
    let outcomes = intervals.scorecard().outcomes;
    let rates = RATES
        .iter()
        .map(|(name, rate)| ((*name).to_owned(), rate(&outcomes)));
    Ok(Record {
        program: program.id.clone(),
        judge: program.judge.clone(),
        bytes: program.bytes,
        commit: commit.to_owned(),
        time: records::now(),
        note: score.note.clone(),
        settings: cell.changes.clone(),
        seed,
        turns: score.to,
        richness: run.richness,
        late: run.late,
        variety: ways,
        births: run.births,
        population: run.population,
        rates: rates.collect(),
    })
}

struct Comparison {
    change: Mean,
    up: usize,
    down: usize,
}

fn compare(row: &Row, baseline: &Row) -> Comparison {
    let pairs = row.runs.iter().zip(&baseline.runs);
    let changes: Vec<_> = pairs
        .map(|(run, base)| run.richness as f64 - base.richness as f64)
        .collect();
    Comparison {
        up: changes.iter().filter(|change| **change > 0.0).count(),
        down: changes.iter().filter(|change| **change < 0.0).count(),
        change: Mean::of(&changes),
    }
}

fn mean(runs: &[Record], read: impl Fn(&Record) -> Option<f64>) -> Mean {
    let values: Vec<_> = runs.iter().filter_map(read).collect();
    Mean::of(&values)
}

type Reading = (&'static str, fn(&Record) -> Option<f64>);
const READINGS: [Reading; 7] = [
    ("late", |run| Some(run.late as f64)),
    ("variety", |run| Some(run.variety)),
    ("births", |run| Some(run.births as f64)),
    ("alive", |run| Some(run.population as f64)),
    ("water", |run| run.rates["water_rate"]),
    ("prey", |run| run.rates["prey_rate"]),
    ("survival", |run| run.rates["offspring_survival_rate"]),
];

fn richness(run: &Record) -> Option<f64> {
    Some(run.richness as f64)
}

fn print_rows(rows: &[Row], seeds: &[u64], out: &mut impl Write) -> Result<()> {
    let mut header = vec!["", "richness", "se", "change", "se", "up", "down"];
    header.extend(READINGS.iter().map(|(name, _)| *name));
    let cells: Vec<_> = rows
        .iter()
        .enumerate()
        .map(|(index, row)| {
            let score = mean(&row.runs, richness);
            let mut cells = vec![row.label.clone(), num(score.mean), num(score.error)];
            if index == row.baseline {
                cells.extend(std::iter::repeat_n("-".to_owned(), 4));
            } else {
                let result = compare(row, &rows[row.baseline]);
                let sign = if result.change.mean > 0.0 { "+" } else { "" };
                cells.push(format!("{sign}{}", num(result.change.mean)));
                cells.push(num(result.change.error));
                cells.extend([result.up.to_string(), result.down.to_string()]);
            }
            cells.extend(
                READINGS
                    .iter()
                    .map(|(_, read)| num(mean(&row.runs, read).mean)),
            );
            cells
        })
        .collect();
    table(out, &header, &cells)?;

    writeln!(out, "\nrichness by seed")?;
    let mut header = vec![String::new()];
    header.extend(seeds.iter().map(u64::to_string));
    let cells: Vec<_> = rows
        .iter()
        .map(|row| {
            let scores = row.runs.iter().map(|run| run.richness.to_string());
            std::iter::once(row.label.clone()).chain(scores).collect()
        })
        .collect();
    table(out, &header, &cells).map_err(Into::into)
}

fn print_json(rows: &[Row], program: &Program, turns: u64, out: &mut impl Write) -> Result<()> {
    let rows = rows.iter().enumerate().map(|(index, row)| {
        let score = mean(&row.runs, richness);
        let change = (index != row.baseline).then(|| {
            let result = compare(row, &rows[row.baseline]);
            json!({ "mean": result.change.mean, "se": result.change.error,
                "up": result.up, "down": result.down })
        });
        let means = READINGS
            .iter()
            .map(|(name, read)| (*name, mean(&row.runs, read).mean));
        json!({ "label": row.label, "program": row.runs[0].program, "bytes": row.runs[0].bytes,
            "settings": row.runs[0].settings, "richness": score.mean, "se": score.error,
            "change": change, "means": means.collect::<BTreeMap<_, _>>(), "runs": row.runs })
    });
    let report = json!({ "program": program.id, "bytes": program.bytes, "turns": turns,
        "rows": rows.collect::<Vec<_>>() });
    writeln!(out, "{report}").map_err(Into::into)
}
