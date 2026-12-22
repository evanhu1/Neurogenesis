mod reads;
mod sweep;
mod tui;

use anyhow::{anyhow, bail, Result};
use reads::ReadCommand;
use serde_json::json;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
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

fn is_mutating(cmd: &str) -> bool {
    matches!(cmd, "step" | "run-to" | "watch")
}

fn take_format<'a>(default: Format, args: &[&'a str]) -> (Format, Vec<&'a str>) {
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
         \x20 new [--config P] [--seed N] [--seed-genome-snapshot P] [--set k=v]... [--scale W,POP] [--threads K] [--report-every R] --out WORLD\n\
         \x20 step [N] --in WORLD [--out WORLD]\n\
         \x20 run-to T --in WORLD [--out WORLD]\n\
         \x20 watch T [--every E] --in WORLD [--out WORLD]\n\
         \x20 bench [N] --in WORLD\n\
         \x20 sweep (alias ecology) --grid k=v,v... --seeds N,N --to T [--out-dir D]\n\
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
    match argv.first().map(String::as_str) {
        Some("world") => run_world_mode(&argv[1..]),
        Some("ecology") => {
            let mut sweep = argv;
            sweep[0] = "sweep".into();
            run_world_mode(&sweep)
        }
        _ => run_world_mode(&argv),
    }
}

fn run_world_mode(argv: &[String]) -> Result<()> {
    let cmd = argv.first().map(String::as_str).unwrap_or("");
    if cmd.is_empty() || cmd == "help" || cmd == "--help" || cmd == "-h" {
        let mut out = io::stdout().lock();
        return print_world_help(&mut out);
    }

    let mut in_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut metrics_flag: Option<String> = None;
    let mut out_dir: String = DEFAULT_OUT_DIR.to_string();
    let mut no_metrics = false;
    let mut rest: Vec<String> = Vec::new();
    let mut it = argv.iter().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--in" => {
                in_path = Some(
                    it.next()
                        .ok_or_else(|| anyhow!("--in needs a path"))?
                        .clone(),
                )
            }
            "--out" => {
                out_path = Some(
                    it.next()
                        .ok_or_else(|| anyhow!("--out needs a path"))?
                        .clone(),
                )
            }
            "--metrics" => {
                metrics_flag = Some(
                    it.next()
                        .ok_or_else(|| anyhow!("--metrics needs a path"))?
                        .clone(),
                )
            }
            "--out-dir" => {
                out_dir = it
                    .next()
                    .ok_or_else(|| anyhow!("--out-dir needs a path"))?
                    .clone()
            }
            "--no-metrics" => no_metrics = true,
            _ => rest.push(a.clone()),
        }
    }
    let cmd_args: Vec<&str> = rest.iter().map(String::as_str).collect();

    if no_metrics && metrics_flag.is_some() {
        bail!("--no-metrics and --metrics cannot be combined");
    }

    if cmd == "sweep" {
        let mut out = io::stdout().lock();
        return sweep::run_sweep(&cmd_args, &out_dir, &mut out);
    }
    if cmd == "tui" {
        return tui::run_tui_cli(&cmd_args, in_path.as_deref(), metrics_flag, no_metrics);
    }

    let mut out = io::stdout().lock();
    if cmd == "new" {
        let dest = out_path.ok_or_else(|| anyhow!("`new` needs --out <world.bin>"))?;
        let app = build_world_cli(&cmd_args, Format::Json, no_metrics, &mut out)?;
        let metrics = resolve_metrics_path(&dest, metrics_flag.as_deref(), no_metrics);
        out.flush()?;
        return app.world.save(&dest, metrics.as_deref());
    }

    let source = in_path.ok_or_else(|| anyhow!("`{cmd}` needs --in <world.bin>"))?;
    let metrics = resolve_metrics_path(&source, metrics_flag.as_deref(), no_metrics);
    let mode = if is_mutating(cmd) {
        OpenMode::Update
    } else {
        OpenMode::Read
    };
    let mut app = App::open(&source, metrics.as_deref(), mode, Format::Json)?;
    let destination = if mode == OpenMode::Update {
        let dest = out_path.as_deref().unwrap_or(&source);
        Some((
            dest,
            destination_metrics(&source, metrics.as_deref(), dest)?,
        ))
    } else {
        None
    };
    app.run_oneshot(cmd, &cmd_args, &mut out)?;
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

    pub(crate) fn run_oneshot(
        &mut self,
        cmd: &str,
        args: &[&str],
        out: &mut impl Write,
    ) -> Result<()> {
        match cmd {
            "step" => self.step(args, out),
            "run-to" => self.run_to(args, out),
            "bench" => self.bench(args, out),
            "watch" => self.watch(args, out),
            "query" => self.query(out),
            other => other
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
        let threads = self.world.simulation().config().intent_parallel_threads;
        let start = std::time::Instant::now();
        self.world.advance(n);
        let elapsed = start.elapsed().as_secs_f64();
        let tps = if elapsed > 0.0 {
            n as f64 / elapsed
        } else {
            0.0
        };
        let ns_per_tick = if n > 0 { elapsed * 1e9 / n as f64 } else { 0.0 };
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

    fn step(&mut self, args: &[&str], out: &mut impl Write) -> Result<()> {
        let (fmt, rest) = take_format(self.format, args);
        let n: u64 = rest.first().map(|s| s.parse()).transpose()?.unwrap_or(1);
        self.world.advance(n);
        self.emit_turn(fmt, out)
    }

    fn run_to(&mut self, args: &[&str], out: &mut impl Write) -> Result<()> {
        let (fmt, rest) = take_format(self.format, args);
        let target: u64 = rest
            .first()
            .ok_or_else(|| anyhow!("run-to needs a target turn"))?
            .parse()?;
        let current = self.world.simulation().turn();
        if target < current {
            bail!("run-to target {target} is behind current turn {current}");
        }
        if target > current {
            self.world.advance(target - current);
        }
        self.emit_turn(fmt, out)
    }

    fn watch(&mut self, args: &[&str], out: &mut impl Write) -> Result<()> {
        let (fmt, rest) = take_format(self.format, args);
        let target: u64 = rest
            .first()
            .ok_or_else(|| anyhow!("watch needs a target turn"))?
            .parse()?;
        let mut every = self.watch_every;
        let mut i = 1;
        while i < rest.len() {
            match rest[i] {
                "--every" => {
                    every = rest
                        .get(i + 1)
                        .copied()
                        .ok_or_else(|| anyhow!("--every needs a value"))?
                        .parse()?;
                    i += 2;
                }
                other => return Err(anyhow!("unknown watch arg `{other}`")),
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

    fn emit_turn(&self, fmt: Format, out: &mut impl Write) -> Result<()> {
        views::turn(&self.world.read(fmt), out)
    }
}

fn build_world_cli(
    args: &[&str],
    format: Format,
    no_metrics: bool,
    out: &mut impl Write,
) -> Result<App> {
    let mut config_path = config::CANONICAL_WORLD_CONFIG_PATH.to_string();
    let mut seed: u64 = 0;
    let mut report_every = DEFAULT_REPORT_EVERY;
    let mut threads: Option<u32> = None;
    let mut scale: Option<(u32, u32)> = None;
    let mut seed_genome_snapshot: Option<String> = None;
    let mut sets: Vec<(String, String)> = Vec::new();
    let (fmt, args) = take_format(format, args);
    let mut i = 0;
    while i < args.len() {
        match args[i] {
            "--config" => {
                config_path = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("--config needs a path"))?
                    .to_string();
                i += 2;
            }
            "--seed" => {
                seed = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("--seed needs a value"))?
                    .parse()?;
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
            "--threads" => {
                let t: u32 = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("--threads needs a value"))?
                    .parse()?;
                if t == 0 {
                    bail!("--threads must be >= 1");
                }
                threads = Some(t);
                i += 2;
            }
            "--seed-genome-snapshot" => {
                seed_genome_snapshot = Some(
                    args.get(i + 1)
                        .ok_or_else(|| anyhow!("--seed-genome-snapshot needs a path"))?
                        .to_string(),
                );
                i += 2;
            }
            "--scale" => {
                let spec = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("--scale needs WIDTH,POP"))?;
                let (w, p) = spec
                    .split_once(',')
                    .ok_or_else(|| anyhow!("--scale wants WIDTH,POP (e.g. 60,300)"))?;
                let w: u32 = w.trim().parse().map_err(|_| anyhow!("bad --scale width"))?;
                let p: u32 = p.trim().parse().map_err(|_| anyhow!("bad --scale pop"))?;
                if w < 2 || p == 0 {
                    bail!("--scale requires width >= 2 and pop >= 1");
                }
                scale = Some((w, p));
                i += 2;
            }
            "--set" => {
                let kv = args
                    .get(i + 1)
                    .ok_or_else(|| anyhow!("--set needs key=value"))?;
                sets.push(
                    config::parse_setting(kv)
                        .ok_or_else(|| anyhow!("--set wants key=value (e.g. food_energy=24)"))?,
                );
                i += 2;
            }
            other => bail!("unknown new arg `{other}`"),
        }
    }

    let founder_genome_pool = match seed_genome_snapshot {
        Some(path) => vec![views::load_founder_genome(path)?],
        None => Vec::new(),
    };
    let world = World::create(NewWorldParams {
        config_path: &config_path,
        seed,
        report_every: (!no_metrics).then_some(report_every),
        threads,
        scale,
        sets: &sets,
        founder_genome_pool,
    })?;
    let sim = world.simulation();
    let scaled = sim.experiment_scaled();
    if fmt.is_json() {
        writeln!(
            out,
            "{}",
            json!({
                "config": config_path,
                "seed": seed,
                "report_every": report_every,
                "threads": sim.config().intent_parallel_threads,
                "world_width": sim.config().world_width,
                "dimensions": 3,
                "food_energy": sim.config().food_energy,
                "num_organisms": sim.config().num_organisms,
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
            "created config={config_path} seed={seed} report_every={report_every} threads={}: world_width={} num_organisms={} turn=0 population={}{scaled_tag}",
            sim.config().intent_parallel_threads,
            sim.config().world_width,
            sim.config().num_organisms,
            sim.organisms().len(),
        )?;
    }
    Ok(App {
        world,
        format,
        watch_every: report_every,
    })
}
