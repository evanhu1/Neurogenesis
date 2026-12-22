mod args;
mod reads;
mod richness;
mod sweep;
mod tui;

use anyhow::{anyhow, bail, Result};
use args::{required, take_format, RunOptions};
use kernel::Universe;
use reads::ReadCommand;
use serde_json::json;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use universe::Neurogenesis;
use views::output::Format;
use views::{
    destination_metrics, resolve_metrics_path, NewWorldParams, OpenMode, World,
    DEFAULT_REPORT_EVERY,
};

const DEFAULT_OUT_DIR: &str = "artifacts/research/runs";

pub(crate) fn run_output_path(out_dir: &str, prefix: &str) -> Result<PathBuf> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| anyhow!("cannot create out-dir `{out_dir}`: {e}"))?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    Ok(PathBuf::from(out_dir).join(format!("{prefix}-{stamp}-{}.json", std::process::id())))
}

enum Command<'a> {
    Step,
    RunTo,
    Watch,
    Bench,
    Query,
    Read(&'a str),
}

impl<'a> Command<'a> {
    fn parse(name: &'a str) -> Self {
        match name {
            "step" => Self::Step,
            "run-to" => Self::RunTo,
            "watch" => Self::Watch,
            "bench" => Self::Bench,
            "query" => Self::Query,
            name => Self::Read(name),
        }
    }

    fn mode(&self) -> OpenMode {
        match self {
            Self::Step | Self::RunTo | Self::Watch => OpenMode::Update,
            Self::Bench | Self::Query | Self::Read(_) => OpenMode::Read,
        }
    }
}

fn step_count(args: &[&str]) -> Result<u64> {
    Ok(args.first().map(|s| s.parse()).transpose()?.unwrap_or(1))
}

fn target_turn(command: &str, args: &[&str]) -> Result<u64> {
    Ok(required(&mut args.iter().copied(), command, "a target turn")?.parse()?)
}

fn print_world_help(out: &mut impl Write) -> Result<()> {
    writeln!(
        out,
        "cli — continuous 3D ecology simulator. JSON by default.\n\
         \n\
         WORLD I/O\n\
         \x20 --in <world.bin>     input world (required except by `new`)\n\
         \x20 --out <world.bin>    output world (mutating commands default to --in)\n\
         \x20 --metrics <path>     metric sidecar (defaults beside the world)\n\
         \x20 --no-metrics         skip metrics and invalidate stale output history\n\
         \n\
         MUTATING\n\
         \x20 new [--seed N] [--seed-genome-snapshot P] [--set k=v]... [--scale W,POP] [--threads K] [--report-every R] --out WORLD\n\
         \x20 step [N] --in WORLD [--out WORLD]\n\
         \x20 run-to T --in WORLD [--out WORLD]\n\
         \x20 watch T [--every E] --in WORLD [--out WORLD]\n\
         \x20 bench [N] --in WORLD\n\
         \x20 sweep (alias ecology) --grid k=v,v... --seeds N,N --to T [--out-dir D]\n\
         \n\
         TUNING\n\
         \x20 richness [--seeds N,N] [--to T] [--set k=v]... score the universe program\n\
         \n\
         READ-ONLY\n\
         \x20 turn | state | scorecard | eco | food | lineage | genome --in WORLD\n\
         \x20 timeseries | inspect | top | hist | find | brain | decide --in WORLD\n\
         \x20 query --in WORLD\n\
         \n\
         INTERACTIVE\n\
         \x20 tui --in WORLD | tui --new [--seed N] [--set k=v]...\n\
         \n\
         See docs/cli.md for command semantics and sidecar rules."
    )
    .map_err(Into::into)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{}", json!({ "error": format!("{e:#}") }));
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut args = argv.iter().map(String::as_str);
    let cmd = match args.next() {
        Some("world") => args.next(),
        Some("ecology") => Some("sweep"),
        cmd => cmd,
    };
    let cmd = match cmd {
        None | Some("" | "help" | "--help" | "-h") => {
            return print_world_help(&mut io::stdout().lock())
        }
        Some(cmd) => cmd,
    };
    let mut in_path = None;
    let mut out_path = None;
    let mut metrics_flag = None;
    let mut out_dir = DEFAULT_OUT_DIR;
    let mut no_metrics = false;
    let mut cmd_args = Vec::new();
    while let Some(arg) = args.next() {
        match arg {
            "--in" => in_path = Some(required(&mut args, arg, "a path")?),
            "--out" => out_path = Some(required(&mut args, arg, "a path")?),
            "--metrics" => metrics_flag = Some(required(&mut args, arg, "a path")?),
            "--out-dir" => out_dir = required(&mut args, arg, "a path")?,
            "--no-metrics" => no_metrics = true,
            _ => cmd_args.push(arg),
        }
    }
    if no_metrics && metrics_flag.is_some() {
        bail!("--no-metrics and --metrics cannot be combined");
    }

    if cmd == "sweep" {
        let mut out = io::stdout().lock();
        return sweep::run_sweep(&cmd_args, out_dir, &mut out);
    }
    if cmd == "richness" {
        return richness::run(&cmd_args, &mut io::stdout().lock());
    }
    if cmd == "tui" {
        return tui::run_tui_cli(&cmd_args, in_path, metrics_flag, no_metrics);
    }

    let mut out = io::stdout().lock();
    if cmd == "new" {
        let dest = out_path.ok_or_else(|| anyhow!("`new` needs --out <world.bin>"))?;
        let app = build_world_cli(&cmd_args, Format::Json, no_metrics, &mut out)?;
        let metrics = resolve_metrics_path(dest, metrics_flag, no_metrics);
        out.flush()?;
        return app.world.save(dest, metrics.as_deref());
    }

    let source = in_path.ok_or_else(|| anyhow!("`{cmd}` needs --in <world.bin>"))?;
    let metrics = resolve_metrics_path(source, metrics_flag, no_metrics);
    let cmd = Command::parse(cmd);
    let mode = cmd.mode();
    let mut app = App::open(source, metrics.as_deref(), mode, Format::Json)?;
    let destination = if mode == OpenMode::Update {
        let dest = out_path.unwrap_or(source);
        Some((dest, destination_metrics(source, metrics.as_deref(), dest)?))
    } else {
        None
    };
    app.execute(cmd, &cmd_args, &mut out)?;
    out.flush()?;
    if let Some((dest, metrics)) = destination {
        app.world.save(dest, metrics.as_deref())?;
    }
    Ok(())
}

struct App {
    world: World,
    format: Format,
    watch_every: u64,
}

impl App {
    fn open(path: &str, metrics: Option<&str>, mode: OpenMode, format: Format) -> Result<Self> {
        let world = World::open(path, metrics, mode)?;
        let watch_every = world.report_every().unwrap_or(DEFAULT_REPORT_EVERY);
        Ok(Self {
            world,
            format,
            watch_every,
        })
    }

    fn execute(&mut self, cmd: Command<'_>, args: &[&str], out: &mut impl Write) -> Result<()> {
        match cmd {
            Command::Step => {
                let (format, args) = take_format(self.format, args);
                self.world.advance(step_count(&args)?);
                views::turn(&self.world.read(format), out)
            }
            Command::RunTo => {
                let (format, args) = take_format(self.format, args);
                let target = target_turn("run-to", &args)?;
                let current = self.world.simulation().turn();
                let count = target.checked_sub(current).ok_or_else(|| {
                    anyhow!("run-to target {target} is behind current turn {current}")
                })?;
                self.world.advance(count);
                views::turn(&self.world.read(format), out)
            }
            Command::Bench => self.bench(args, out),
            Command::Watch => self.watch(args, out),
            Command::Query => self.query(out),
            Command::Read(other) => other
                .parse::<ReadCommand>()
                .map_err(|_| anyhow!("unknown command `{other}` (try `help`)"))?
                .run(self, args, out),
        }
    }

    fn query(&self, out: &mut impl Write) -> Result<()> {
        let stdin = io::stdin();
        let mut failures = 0usize;
        for line in stdin.lock().lines() {
            let line = line?;
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut parts = line.split_whitespace();
            let sub = parts.next().unwrap_or("");
            let sub_args: Vec<&str> = parts.collect();
            let result = sub
                .parse::<ReadCommand>()
                .map_err(|_| anyhow!("`{sub}` is not a read command (not allowed in query)"))
                .and_then(|cmd| cmd.run(self, &sub_args, out));
            if let Err(e) = result {
                failures += 1;
                writeln!(
                    out,
                    "{}",
                    json!({ "error": e.to_string(), "command": line })
                )?;
            }
            out.flush()?;
        }
        if failures > 0 {
            bail!("query completed with {failures} failed command(s)");
        }
        Ok(())
    }

    fn bench(&mut self, args: &[&str], out: &mut impl Write) -> Result<()> {
        let (fmt, rest) = take_format(self.format, args);
        let n: u64 = rest
            .first()
            .map(|s| s.parse())
            .transpose()?
            .unwrap_or(100_000);
        if n == 0 {
            bail!("bench needs N >= 1");
        }
        let recording = self.world.report_every().is_some();
        let threads = self.world.simulation().threads();
        let start = std::time::Instant::now();
        self.world.advance(n);
        let elapsed = start.elapsed().as_secs_f64();
        let tps = if elapsed > 0.0 {
            n as f64 / elapsed
        } else {
            0.0
        };
        let ns_per_tick = elapsed * 1e9 / n as f64;
        let turn = self.world.simulation().turn();
        if fmt.is_json() {
            return writeln!(
                out,
                "{}",
                json!({
                    "ticks": n,
                    "seconds": elapsed,
                    "ticks_per_sec": tps,
                    "ns_per_tick": ns_per_tick,
                    "recording": recording,
                    "threads": threads,
                    "turn": turn,
                })
            )
            .map_err(Into::into);
        }
        writeln!(
            out,
            "bench: {n} ticks in {elapsed:.3}s = {tps:.0} ticks/s ({ns_per_tick:.0} ns/tick) \
             [recording={recording} threads={threads}] turn={turn}{}",
            if cfg!(debug_assertions) {
                "  (debug build — rebuild with --release for real throughput)"
            } else {
                ""
            }
        )
        .map_err(Into::into)
    }

    fn watch(&mut self, args: &[&str], out: &mut impl Write) -> Result<()> {
        let (fmt, rest) = take_format(self.format, args);
        let target = target_turn("watch", &rest)?;
        let mut every = self.watch_every;
        let mut args = rest.into_iter().skip(1);
        while let Some(arg) = args.next() {
            match arg {
                "--every" => every = required(&mut args, arg, "a value")?.parse()?,
                other => bail!("unknown watch arg `{other}`"),
            }
        }
        if every == 0 {
            return Err(anyhow!("--every must be >= 1"));
        }
        let current = self.world.simulation().turn();
        if target <= current {
            return Err(anyhow!(
                "watch target {target} must be > current turn {current}"
            ));
        }

        while self.world.simulation().turn() < target {
            let now = self.world.simulation().turn();
            let step = every.min(target - now);
            self.world.advance(step);
            views::watch_row(&self.world.read(fmt), out)?;
        }
        Ok(())
    }
}

fn build_world_cli(
    args: &[&str],
    format: Format,
    no_metrics: bool,
    out: &mut impl Write,
) -> Result<App> {
    let mut options = RunOptions::default();
    let mut seed = 0;
    let mut scale = None;
    let mut seed_genome_snapshot = None;
    let mut sets = Vec::new();
    let (fmt, args) = take_format(format, args);
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg {
            "--seed" => seed = required(&mut args, arg, "a value")?.parse()?,
            "--seed-genome-snapshot" => {
                seed_genome_snapshot = Some(required(&mut args, arg, "a path")?)
            }
            "--scale" => {
                let spec = required(&mut args, arg, "WIDTH,POP")?;
                let (w, p) = spec
                    .split_once(',')
                    .ok_or_else(|| anyhow!("--scale wants WIDTH,POP (e.g. 60,300)"))?;
                let w: u32 = w.trim().parse().map_err(|_| anyhow!("bad --scale width"))?;
                let p: u32 = p.trim().parse().map_err(|_| anyhow!("bad --scale pop"))?;
                if w < 2 || p == 0 {
                    bail!("--scale requires width >= 2 and pop >= 1");
                }
                scale = Some((w, p));
            }
            "--set" => {
                let kv = required(&mut args, arg, "key=value")?;
                sets.push(
                    kernel::parse_setting(kv)
                        .ok_or_else(|| anyhow!("--set wants key=value (e.g. food_energy=24)"))?,
                );
            }
            _ if options.consume(arg, &mut args)? => {}
            other => bail!("unknown new arg `{other}`"),
        }
    }

    let RunOptions {
        report_every,
        threads,
    } = options;
    let founders = match seed_genome_snapshot {
        Some(path) => vec![views::load_founder_genome(path)?],
        None => Vec::new(),
    };
    let world = World::create(NewWorldParams {
        seed,
        report_every: (!no_metrics).then_some(report_every),
        threads,
        scale,
        sets: &sets,
        founders,
    })?;
    let sim = world.simulation();
    let scaled = sim.scaled();
    if fmt.is_json() {
        writeln!(
            out,
            "{}",
            json!({
                "universe": <Neurogenesis as Universe>::NAME,
                "seed": seed,
                "report_every": report_every,
                "threads": sim.threads(),
                "world_width": sim.settings().world_width,
                "dimensions": 3,
                "food_energy": sim.settings().food_energy,
                "num_organisms": sim.settings().num_organisms,
                "overrides": sets.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>(),
                "turn": 0,
                "population": sim.organisms().len(),
                "scaled": scaled,
            })
        )?;
    } else {
        let scaled_tag = if scaled {
            "  [scaled: non-canonical]"
        } else {
            ""
        };
        writeln!(
            out,
            "created seed={seed} report_every={report_every} threads={}: world_width={} num_organisms={} turn=0 population={}{scaled_tag}",
            sim.threads(),
            sim.settings().world_width,
            sim.settings().num_organisms,
            sim.organisms().len(),
        )?;
    }
    Ok(App {
        world,
        format,
        watch_every: report_every,
    })
}
