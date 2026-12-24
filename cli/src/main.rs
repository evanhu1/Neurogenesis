mod program;
mod records;
mod score;
mod variant;

use anyhow::{bail, ensure, Context, Result};
use clap::{Args, Parser, Subcommand};
use kernel::{list_settings, parse_setting, OrganismId};
use program::Program;
use serde_json::{json, Map, Value};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};
use universe::{Genome, Settings};
use views::output::{plain, table, Format};
use views::{FindOptions, HistoryTable, NewWorldParams, World, DEFAULT_REPORT_EVERY};

const HELP: &str = "\
Examples:
  cargo cli new w.bin --to 6000         make a world
  cargo cli show w.bin                  read it; then try species, kinds, history, life
  cargo cli score --vs main             score your edit to universe/ against main

`cargo cli` rebuilds the binary when the source changed. A world is one file holding the
simulation and its history, so `cp` forks it. Use one writer per file. `help COMMAND` says more.";

const REPLAY_HELP: &str = "\
The same seed and settings give the same world on any number of threads, so `new --seed N --to T`
recreates a run that `score` logged. `cli settings` lists the settings.";

const RUN_HELP: &str = "\
Repeat an interrupted run to finish it. With --out and --set, one evolved world can face several
futures. `show` lists settings changed this way.";

const KINDS_HELP: &str = "\
A new kind starts at a birth whose line has more children per life than luck explains, next to
relatives born at the same time and place. Its name is the ID of that first member. `stock` is
everyone else. `score` counts the same kinds.
Needs a world made by `new`; worlds made in the browser do not record past lives.";

fn filter_help() -> String {
    format!(
        "A filter joins comparisons (< <= > >= == !=) with `and` or `or`, read left to right:\n  \
         'kind == 7782 and prey > 3'\n\n\
         kind is a name from `kinds`, or 0 for stock.\n\
         water and prey are the energy taken from each so far. Skin, mouth and nose are scents, each\n\
         made of three odors.\n\nFields: {}",
        views::field_names()
    )
}

fn species_help() -> String {
    format!(
        "A species is a group that smells and eats like one typical member. Those under 1% of the\n\
         living are left out. Its skin is what it smells of, in red, green and blue. Its mouth is the\n\
         scent it eats best, and its nose the scent it knows. Drinkers take at least four fifths of\n\
         their energy from the water, hunters from prey, and omnivores mix the two. Under each\n\
         species stand its instincts, the strong links from a sense to an action, with the share of\n\
         members that have each one and its mean weight. One without a `when` always holds.\n\n{}",
        filter_help()
    )
}

fn history_help() -> String {
    format!(
        "Each row averages the turns since the row above; births, deaths and meals are per turn.\n\
         A rate pools 100 turns, or `new --report-every`, and lands in the row where they end.\n\n\
         Columns: {}",
        views::column_names()
    )
}

#[derive(Parser)]
#[command(
    name = "cli",
    about = "Run, read and score universes. A world is one file.",
    after_help = HELP,
    max_term_width = 100
)]
struct Cli {
    #[arg(long, global = true, help = "Print JSON instead of text")]
    json: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    #[command(about = "Create a world, and run it if --to is given", after_help = REPLAY_HELP)]
    New(New),
    #[command(about = "Run a world to a turn, saving at every printed row", after_help = RUN_HELP)]
    Run(Run),
    #[command(about = "Overview: settings, population, history, diet, deaths, generations")]
    Show {
        #[arg(help = "World file")]
        world: String,
    },
    #[command(about = "Counts and rates over time", after_help = history_help())]
    History {
        #[arg(help = "World file")]
        world: String,
        #[command(flatten)]
        rows: Rows,
        #[arg(long, help = "First turn to include")]
        from: Option<u64>,
    },
    #[command(about = "New kinds of life: where they came from, what they eat, how they fared", after_help = KINDS_HELP)]
    Kinds {
        #[arg(help = "World file")]
        world: String,
    },
    #[command(about = "Distribution of inherited traits and their change since the start", after_help = filter_help())]
    Genes {
        #[arg(help = "World file")]
        world: String,
        #[arg(help = "Only organisms matching a filter, such as 'kind == 812'")]
        filter: Option<String>,
    },
    #[command(about = "Living species: their bodies, prey and what they have evolved to do", after_help = species_help())]
    Species {
        #[arg(help = "World file")]
        world: String,
        #[arg(help = "Only organisms matching a filter, such as 'kind == 812'")]
        filter: Option<String>,
    },
    #[command(about = "List living organisms that match a filter", after_help = filter_help())]
    Find {
        #[arg(help = "World file")]
        world: String,
        #[arg(help = "Such as 'age > 100 and prey > 0'; leave out for all")]
        filter: Option<String>,
        #[arg(long, help = "Comma-separated fields, listed below")]
        fields: Option<String>,
        #[arg(long, help = "Sort by a field, largest first")]
        sort: Option<String>,
        #[arg(long, requires = "sort", help = "Sort smallest first")]
        ascending: bool,
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    #[command(about = "Histogram of one field over living organisms", after_help = filter_help())]
    Hist {
        #[arg(help = "World file")]
        world: String,
        field: String,
        filter: Option<String>,
    },
    #[command(about = "One organism, alive or dead: life, ancestors, senses, drives")]
    Life {
        #[arg(help = "World file")]
        world: String,
        id: u64,
    },
    #[command(about = "The brain of a living organism: links from senses to actions")]
    Brain {
        #[arg(help = "World file")]
        world: String,
        id: u64,
        #[arg(long, help = "Print a Graphviz graph")]
        dot: bool,
    },
    #[command(about = "Settings and their defaults")]
    Settings {
        #[arg(help = "Only names containing this text")]
        filter: Option<String>,
    },
    #[command(about = "Score this universe program, and compare settings or programs")]
    Score(score::Score),
    #[command(
        about = "Every program and setting scored so far, newest last",
        after_help = "Compare two programs with `diff -r`, or copy one back over universe/."
    )]
    Log {
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long, default_value_os_t = records::default_folder())]
        records: PathBuf,
    },
}

#[derive(Args)]
struct Rows {
    #[arg(long, default_value_t = 10, value_parser = clap::value_parser!(u64).range(1..), help = "Number of rows")]
    rows: u64,
    #[arg(long, help = "Comma-separated columns; `history --help` lists them")]
    cols: Option<String>,
}

#[derive(Args)]
struct New {
    #[arg(help = "World file")]
    world: String,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    #[arg(long, value_name = "KEY=VALUE", value_parser = setting, help = "Override a setting; repeatable")]
    set: Vec<(String, String)>,
    #[arg(
        long,
        value_name = "WORLD:ID",
        help = "Found the world with this organism's genome; repeatable"
    )]
    founder: Vec<String>,
    #[arg(long, value_name = "TURN", help = "Run to this turn")]
    to: Option<u64>,
    #[arg(long, default_value_t = DEFAULT_REPORT_EVERY, help = "Turns pooled in each recorded rate")]
    report_every: u64,
    #[arg(
        long,
        help = "Worker threads, 8 by default; results never depend on it"
    )]
    threads: Option<u32>,
    #[command(flatten)]
    rows: Rows,
}

#[derive(Args)]
struct Run {
    #[arg(help = "World file")]
    world: String,
    #[arg(help = "Turn to reach, or +N for N more turns")]
    to: String,
    #[arg(long, help = "Write here and leave WORLD as it is")]
    out: Option<String>,
    #[arg(long, value_name = "KEY=VALUE", value_parser = setting, help = "Change a setting from here on; repeatable")]
    set: Vec<(String, String)>,
    #[arg(long, help = "Worker threads; results never depend on it")]
    threads: Option<u32>,
    #[command(flatten)]
    rows: Rows,
}

fn setting(text: &str) -> Result<(String, String), String> {
    parse_setting(text).ok_or_else(|| "expected KEY=VALUE, such as matter=0.05".into())
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) if is_closed_pipe(&e) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

fn is_closed_pipe(error: &anyhow::Error) -> bool {
    let cause = error.downcast_ref::<io::Error>();
    cause.is_some_and(|e| e.kind() == io::ErrorKind::BrokenPipe)
}

fn run(cli: Cli) -> Result<()> {
    let format = Format::from_flag(cli.json);
    let mut out = io::stdout().lock();
    let out = &mut out;
    let open = |path: &str| World::open(path);
    match cli.command {
        Command::New(new) => create(new, format, out),
        Command::Run(run) => resume(run, format, out),
        Command::Show { world } => views::show(&open(&world)?.read(format), out),
        Command::History { world, rows, from } => {
            let world = open(&world)?;
            let cols = rows.cols.as_deref();
            views::history(&world.read(format), cols, from, rows.rows, out)
        }
        Command::Kinds { world } => views::kinds(&open(&world)?.read(format), out),
        Command::Genes { world, filter } => {
            views::genome(&open(&world)?.read(format), filter.as_deref(), out)
        }
        Command::Species { world, filter } => {
            views::species(&open(&world)?.read(format), filter.as_deref(), out)
        }
        Command::Find {
            world,
            filter,
            fields,
            sort,
            ascending,
            limit,
        } => {
            let options = FindOptions {
                expression: filter.as_deref(),
                fields: fields.as_deref(),
                sort: sort.as_deref(),
                ascending,
                limit: Some(limit),
            };
            views::find(&open(&world)?.read(format), options, out)
        }
        Command::Hist {
            world,
            field,
            filter,
        } => views::hist(&open(&world)?.read(format), &field, filter.as_deref(), out),
        Command::Life { world, id } => views::life(&open(&world)?.read(format), id, out),
        Command::Brain { world, id, dot } => {
            views::brain(&open(&world)?.read(format), id, dot, out)
        }
        Command::Settings { filter } => settings(filter.as_deref().unwrap_or(""), format, out),
        Command::Score(score) => {
            check_build()?;
            score::run(&score, format, out)
        }
        Command::Log { limit, records } => records::print_log(&records, limit, format, out),
    }
}

fn root() -> &'static Path {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest.parent().expect("workspace root")
}

fn built_program() -> Program {
    Program {
        id: env!("PROGRAM_ID").into(),
        bytes: env!("PROGRAM_BYTES").parse().expect("program size"),
        judge: env!("PROGRAM_JUDGE").into(),
    }
}

fn check_build() -> Result<()> {
    let Ok(source) = Program::read(root()) else {
        return Ok(());
    };
    let built = built_program();
    ensure!(
        source.id == built.id && source.judge == built.judge,
        "the source changed after this binary was built; use `cargo cli`, which rebuilds it"
    );
    Ok(())
}

fn founder(spec: &str) -> Result<Genome> {
    let (path, id) = spec
        .rsplit_once(':')
        .context("--founder wants WORLD:ID, such as run.bin:412")?;
    let world = World::open(path)?;
    let id = OrganismId(id.parse().context("--founder wants a numeric ID")?);
    let organism = world.simulation().organism(id);
    let organism = organism.with_context(|| format!("no living organism {} in {path}", id.0))?;
    Ok(organism.genome.clone())
}

fn create(new: New, format: Format, out: &mut impl Write) -> Result<()> {
    check_build()?;
    let founders = new.founder.iter().map(|spec| founder(spec));
    let world = World::create(NewWorldParams {
        seed: new.seed,
        report_every: new.report_every,
        threads: new.threads,
        sets: &new.set,
        founders: founders.collect::<Result<_>>()?,
        lives: true,
    })?;
    world.save(&new.world)?;
    advance(
        world,
        new.to.unwrap_or(0),
        &new.world,
        &new.rows,
        format,
        out,
    )
}

fn resume(run: Run, format: Format, out: &mut impl Write) -> Result<()> {
    check_build()?;
    let mut world = World::open(&run.world)?;
    if let Some(threads) = run.threads {
        world.set_threads(threads);
    }
    if !run.set.is_empty() {
        world.change(&run.set)?;
    }
    let now = world.simulation().turn();
    let target = match run.to.strip_prefix('+') {
        Some(more) => now + more.parse::<u64>().context("expected +N")?,
        None => run.to.parse().context("expected a turn or +N")?,
    };
    if target < now {
        bail!("{} is already at turn {now}", run.world);
    }
    let path = run.out.as_ref().unwrap_or(&run.world);
    world.save(path)?;
    advance(world, target, path, &run.rows, format, out)
}

fn advance(
    mut world: World,
    target: u64,
    path: &str,
    rows: &Rows,
    format: Format,
    out: &mut impl Write,
) -> Result<()> {
    let start = world.simulation().turn();
    let history = HistoryTable::new(rows.cols.as_deref())?;
    let turns = target.saturating_sub(start);
    let mut spent = Duration::ZERO;
    let rows = rows.rows.min(turns);
    for row in 0..rows {
        let from = world.simulation().turn();
        let to = start + turns * (row + 1) / rows;
        let clock = Instant::now();
        world.advance(to - from);
        spent += clock.elapsed();
        world.save(path)?;
        if !format.is_json() {
            if row == 0 {
                history.header(out)?;
            }
            history.row(&world.read(format), from..to, out)?;
            out.flush()?;
        }
    }
    let sim = world.simulation();
    let speed = turns as f64 / spent.as_secs_f64().max(f64::MIN_POSITIVE);
    if format.is_json() {
        let report = json!({
            "world": path, "turn": sim.turn(), "population": sim.organisms().len(),
            "seconds": spent.as_secs_f64(), "turns_per_second": speed, "threads": sim.threads(),
        });
        return writeln!(out, "{report}").map_err(Into::into);
    }
    write!(
        out,
        "{path}: turn {}, {} alive",
        sim.turn(),
        sim.organisms().len()
    )?;
    if turns > 0 {
        let threads = sim.threads();
        write!(out, ", {speed:.0} turns/s on {threads} threads")?;
    }
    writeln!(out).map_err(Into::into)
}

fn settings(filter: &str, format: Format, out: &mut impl Write) -> Result<()> {
    let list = list_settings(&Settings::default())?.into_iter();
    let list = list.filter(|(name, _)| name.contains(filter));
    if format.is_json() {
        let map: Map<String, Value> = list.collect();
        return writeln!(out, "{}", Value::Object(map)).map_err(Into::into);
    }
    let rows: Vec<_> = list
        .map(|(name, value)| vec![name, plain(&value)])
        .collect();
    table(out, &["setting", "default"], &rows).map_err(Into::into)
}
