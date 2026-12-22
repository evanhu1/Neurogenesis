//! Stateless world-as-file interface for the artificial-life simulation.
//! See docs/cli.md for the file and metric sidecar lifecycle.

mod dashboards;
mod sweep;
mod tui;

use anyhow::{anyhow, bail, Result};
use serde_json::json;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use views::output::Format;
use views::{
    advance, build_world, destination_metrics, load_checkpoint, resolve_metrics_path,
    save_checkpoint, start_recording, take_format, NewWorldParams, ReadCtx, Recorder,
};
use world_sim::Simulation;

pub(crate) const DEFAULT_CONFIG: &str = config::CANONICAL_WORLD_CONFIG_PATH;
/// Matches the server's default. Override with `new --report-every`.
pub(crate) const REPORT_EVERY: u64 = 10_000;
/// Default directory for generated research runs. Override with `--out-dir`.
const DEFAULT_OUT_DIR: &str = "artifacts/research/runs";

/// Build a timestamped result-file path under `out_dir`, creating the directory.
/// Run modes (sweep, …) write their result artifact here so output is durable
/// and discoverable rather than scrolled past in stdout.
pub(crate) fn run_output_path(out_dir: &str, prefix: &str) -> Result<PathBuf> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| anyhow!("cannot create out-dir `{out_dir}`: {e}"))?;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    // PID suffix so two sweeps started in the same millisecond don't collide.
    Ok(PathBuf::from(out_dir).join(format!("{prefix}-{stamp}-{}.json", std::process::id())))
}

/// Commands that advance / create a world and therefore persist it (`--out`,
/// defaulting to `--in`). Everything else is a pure read.
fn is_mutating(cmd: &str) -> bool {
    matches!(cmd, "new" | "step" | "run-to" | "watch")
}

/// Pure-read commands: read the loaded world, write only stdout, never `--out`.
/// These are the commands allowed inside `query` batch mode.
fn is_read_only(cmd: &str) -> bool {
    matches!(
        cmd,
        "turn"
            | "scorecard"
            | "pillars"
            | "state"
            | "eco"
            | "food"
            | "lineage"
            | "genome"
            | "timeseries"
            | "inspect"
            | "top"
            | "hist"
            | "find"
            | "brain"
            | "decide"
    )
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
        // Structured, single-line error for the agent driving us over the shell.
        eprintln!("{}", json!({ "error": format!("{e:#}") }));
        std::process::exit(1);
    }
}

/// One-shot entry point. Parses `argv` into `<command> [global flags] [command
/// args]`, loads the world (and auto-following metric sidecar), runs the single
/// command, then persists the world + sidecar for mutating commands.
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

    // Pull global flags (orthogonal to every command) out of the arg stream.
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

    // Run modes that own their world(s) and emit a result file, not --in/--out.
    if cmd == "sweep" {
        let mut out = io::stdout().lock();
        return sweep::run_sweep(&cmd_args, &out_dir, &mut out);
    }
    // Human-facing interactive mode: a resident world driven from a split-pane
    // TUI, as opposed to the agent-facing one-shot commands below. `--in` is a
    // global flag (already pulled above), so hand it through explicitly.
    if cmd == "tui" {
        return tui::run_tui_cli(&cmd_args, in_path.as_deref(), metrics_flag, no_metrics);
    }

    let mut app = App {
        sim: None,
        recorder: None,
        report_every: REPORT_EVERY,
        format: Format::Json, // JSON by default for the agent CLI; `--text` overrides.
        scaled: false,
    };
    let mut out = io::stdout().lock();
    let mutating = is_mutating(cmd);

    let destination = if cmd == "new" {
        let dest = out_path.ok_or_else(|| anyhow!("`new` needs --out <world.bin>"))?;
        build_world_cli(&mut app, &cmd_args, &mut out)?;
        if !no_metrics {
            app.start_recording()?;
        }
        let metrics = resolve_metrics_path(&dest, metrics_flag.as_deref(), no_metrics);
        Some((dest, metrics))
    } else {
        let source = in_path.ok_or_else(|| anyhow!("`{cmd}` needs --in <world.bin>"))?;
        let metrics = resolve_metrics_path(&source, metrics_flag.as_deref(), no_metrics);
        let (sim, recorder) = load_checkpoint(&source, metrics.as_deref())?;
        app.scaled = sim.experiment_scaled();
        app.sim = Some(sim);
        if let Some(rec) = recorder {
            app.report_every = rec.intervals.report_every();
            app.recorder = Some(rec);
        } else if mutating && !no_metrics {
            app.start_recording()?;
        }
        let destination = if mutating {
            let dest = out_path.unwrap_or_else(|| source.clone());
            let metrics = destination_metrics(&source, metrics.as_deref(), &dest)?;
            Some((dest, metrics))
        } else {
            None
        };
        app.run_oneshot(cmd, &cmd_args, &mut out)?;
        destination
    };

    out.flush()?;
    if let Some((dest, metrics)) = destination {
        save_checkpoint(
            app.sim.as_ref().expect("world loaded"),
            &dest,
            app.recorder.as_ref().zip(metrics.as_deref()),
        )?;
    }
    Ok(())
}

/// CLI-side state: the loaded world, its optional metric recorder, and the
/// presentation defaults. All heavy lifting (IO, advancement, reads) is
/// delegated to `views`; this struct just holds the pieces a `ReadCtx`
/// borrows and the mutating-command loop advances.
pub(crate) struct App {
    pub(crate) sim: Option<Simulation>,
    pub(crate) recorder: Option<Recorder>,
    pub(crate) report_every: u64,
    pub(crate) format: Format,
    pub(crate) scaled: bool,
}

impl App {
    fn sim(&mut self) -> Result<&mut Simulation> {
        self.sim
            .as_mut()
            .ok_or_else(|| anyhow!("no world loaded (use --in <world.bin>)"))
    }

    /// Borrow the loaded world + recorder as a read context for `views`.
    pub(crate) fn read_ctx(&self) -> Result<ReadCtx<'_>> {
        Ok(ReadCtx {
            sim: self
                .sim
                .as_ref()
                .ok_or_else(|| anyhow!("no world loaded (use --in <world.bin>)"))?,
            recorder: self.recorder.as_ref(),
            report_every: self.report_every,
            format: self.format,
            scaled: self.scaled,
        })
    }

    /// Begin recording on the current world (fresh ledger, live population
    /// back-registered). Used when `new` mints a sidecar and when a mutating
    /// command finds no existing sidecar to extend.
    pub(crate) fn start_recording(&mut self) -> Result<()> {
        let sim = self
            .sim
            .as_ref()
            .ok_or_else(|| anyhow!("no world loaded to record"))?;
        self.recorder = Some(start_recording(sim, self.report_every));
        Ok(())
    }

    /// Advance `n` ticks through the shared recording-aware path.
    pub(crate) fn advance(&mut self, n: u64) -> Result<()> {
        let sim = self
            .sim
            .as_mut()
            .ok_or_else(|| anyhow!("no world loaded (use --in <world.bin>)"))?;
        advance(sim, self.recorder.as_mut(), n);
        Ok(())
    }

    /// Run one command against the already-loaded world. `new` is handled by the
    /// orchestrator (it constructs rather than reads), so it is not here.
    pub(crate) fn run_oneshot(
        &mut self,
        cmd: &str,
        args: &[&str],
        out: &mut impl Write,
    ) -> Result<()> {
        if is_read_only(cmd) {
            return self.run_read(cmd, args, out);
        }
        match cmd {
            "step" => self.step(args, out),
            "run-to" => self.run_to(args, out),
            "bench" => self.bench(args, out),
            "watch" => self.watch(args, out),
            "query" => self.query(out),
            other => bail!("unknown command `{other}` (try `help`)"),
        }
    }

    /// Dispatch a pure-read command to `views` against a borrowed context.
    pub(crate) fn run_read(
        &mut self,
        cmd: &str,
        args: &[&str],
        out: &mut impl Write,
    ) -> Result<()> {
        let ctx = self.read_ctx()?;
        match cmd {
            "turn" => views::turn(&ctx, args, out),
            "scorecard" | "pillars" => views::scorecard(&ctx, args, out),
            "state" => views::state(&ctx, args, out),
            "eco" => views::eco(&ctx, args, out),
            "food" => views::food(&ctx, args, out),
            "lineage" => views::lineage(&ctx, args, out),
            "genome" => views::genome(&ctx, args, out),
            "timeseries" => views::timeseries(&ctx, args, out),
            "inspect" => views::inspect(&ctx, args, out),
            "top" => views::top(&ctx, args, out),
            "hist" => views::hist(&ctx, args, out),
            "find" => views::find(&ctx, args, out),
            "brain" => views::brain(&ctx, args, out),
            "decide" => views::decide(&ctx, args, out),
            other => bail!("unknown read command `{other}` (try `help`)"),
        }
    }

    /// Batch-read mode: load the world once, then run many pure-read commands
    /// from stdin (one per line), so a burst of probes pays a single
    /// deserialize. Each line emits its own result; a failing line emits an
    /// `{"error": …}` line and the batch continues. Mutating commands are
    /// rejected (use a real `step`/`run-to` invocation for those).
    fn query(&mut self, out: &mut impl Write) -> Result<()> {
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
            let result = if is_read_only(sub) {
                self.run_read(sub, &sub_args, out)
            } else {
                Err(anyhow!(
                    "`{sub}` is not a read command (not allowed in query)"
                ))
            };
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

    /// Time `n` ticks through the current advance path (respects the recorder
    /// state) and report throughput. Advances the simulation by `n`.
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
        let recording = self.recorder.is_some();
        let threads = self.sim()?.config().intent_parallel_threads;
        let start = std::time::Instant::now();
        self.advance(n)?;
        let elapsed = start.elapsed().as_secs_f64();
        let tps = if elapsed > 0.0 {
            n as f64 / elapsed
        } else {
            0.0
        };
        let ns_per_tick = if n > 0 { elapsed * 1e9 / n as f64 } else { 0.0 };
        let turn = self.sim()?.turn();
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
        self.advance(n)?;
        self.emit_turn(fmt, out)
    }

    fn run_to(&mut self, args: &[&str], out: &mut impl Write) -> Result<()> {
        let (fmt, rest) = take_format(self.format, args);
        let target: u64 = rest
            .first()
            .ok_or_else(|| anyhow!("run-to needs a target turn"))?
            .parse()?;
        let current = self.sim()?.turn();
        if target < current {
            bail!("run-to target {target} is behind current turn {current}");
        }
        if target > current {
            self.advance(target - current)?;
        }
        self.emit_turn(fmt, out)
    }

    pub(crate) fn emit_turn(&mut self, fmt: Format, out: &mut impl Write) -> Result<()> {
        let t = self.sim()?.turn();
        if fmt.is_json() {
            writeln!(out, "{}", json!({ "turn": t })).map_err(Into::into)
        } else {
            writeln!(out, "turn = {t}").map_err(Into::into)
        }
    }
}

/// `new`: parse the constructor args, build the world via `views`, print the
/// summary line, and install the world into `app`. Persistence is the caller's.
pub(crate) fn build_world_cli(app: &mut App, args: &[&str], out: &mut impl Write) -> Result<()> {
    let mut config_path = DEFAULT_CONFIG.to_string();
    let mut seed: u64 = 0;
    let mut report_every: u64 = REPORT_EVERY;
    let mut threads: Option<u32> = None;
    let mut scale: Option<(u32, u32)> = None;
    let mut seed_genome_snapshot: Option<String> = None;
    let mut sets: Vec<(String, String)> = Vec::new();
    let (fmt, args) = take_format(app.format, args);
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
                let (k, v) = kv
                    .split_once('=')
                    .ok_or_else(|| anyhow!("--set wants key=value (e.g. food_energy=24)"))?;
                sets.push((k.trim().to_string(), v.trim().to_string()));
                i += 2;
            }
            other => bail!("unknown new arg `{other}`"),
        }
    }

    let founder_genome_pool = if let Some(path) = seed_genome_snapshot.as_deref() {
        let file = std::fs::File::open(path)
            .map_err(|e| anyhow!("cannot open seed genome snapshot `{path}`: {e}"))?;
        let genome = bincode::deserialize_from(file)
            .map_err(|e| anyhow!("cannot decode seed genome snapshot `{path}`: {e}"))?;
        vec![genome]
    } else {
        Vec::new()
    };
    let built = build_world(NewWorldParams {
        config_path: config_path.clone(),
        seed,
        report_every,
        threads,
        scale,
        sets: sets.clone(),
        founder_genome_pool,
    })?;
    let sim = built.sim;
    let scaled = built.scaled;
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
    app.sim = Some(sim);
    app.recorder = None;
    app.report_every = report_every;
    app.scaled = scaled;
    Ok(())
}
