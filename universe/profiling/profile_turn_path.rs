#[cfg(feature = "profiling")]
use kernel::{parse_setting, resolve_settings};
#[cfg(feature = "profiling")]
use std::time::{Duration, Instant};
#[cfg(feature = "profiling")]
use universe::profiling::{self, PhaseCounterSnapshot, ProfilingSnapshot};
#[cfg(feature = "profiling")]
use universe::Simulation;

#[cfg(feature = "profiling")]
struct Args {
    turns: u32,
    warmup_turns: u32,
    seed: u64,
    threads: u32,
    overrides: Vec<(String, String)>,
}

#[cfg(feature = "profiling")]
fn main() {
    if let Err(err) = run() {
        eprintln!("{err}");
        std::process::exit(1);
    }
}

#[cfg(not(feature = "profiling"))]
fn main() {
    eprintln!(
        "This example requires the `profiling` feature.\n\
         Run: cargo run -p universe --release --features profiling --example profile_turn_path -- --help"
    );
    std::process::exit(1);
}

#[cfg(feature = "profiling")]
fn run() -> Result<(), String> {
    let args = parse_args()?;
    let settings = resolve_settings(&args.overrides).map_err(|err| err.to_string())?;
    let mut sim = Simulation::new(settings, args.seed)
        .map_err(|err| format!("failed to initialize simulation: {err}"))?;
    sim.set_threads(args.threads);

    if args.warmup_turns > 0 {
        sim.advance_n(args.warmup_turns);
    }

    profiling::reset();
    let started = Instant::now();
    sim.advance_n(args.turns);
    let elapsed = started.elapsed();
    let snapshot = profiling::snapshot();

    print_report(&args, &sim, &snapshot, elapsed);
    Ok(())
}

#[cfg(feature = "profiling")]
fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        turns: 1_000,
        warmup_turns: 200,
        seed: 42,
        threads: kernel::DEFAULT_THREADS,
        overrides: Vec::new(),
    };

    let mut iter = std::env::args().skip(1);
    while let Some(flag) = iter.next() {
        match flag.as_str() {
            "--turns" => args.turns = parse_value(&mut iter, "--turns")?,
            "--warmup-turns" => args.warmup_turns = parse_value(&mut iter, "--warmup-turns")?,
            "--seed" => args.seed = parse_value(&mut iter, "--seed")?,
            "--threads" => args.threads = parse_value(&mut iter, "--threads")?,
            "--set" => {
                let setting: String = parse_value(&mut iter, "--set")?;
                let pair = parse_setting(&setting).ok_or("`--set` wants key=value")?;
                args.overrides.push(pair);
            }
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            _ => {
                return Err(format!("unknown flag `{flag}`. Use `--help` for usage."));
            }
        }
    }

    if args.turns == 0 {
        return Err("`--turns` must be >= 1".to_owned());
    }

    Ok(args)
}

#[cfg(feature = "profiling")]
fn parse_value<T>(iter: &mut impl Iterator<Item = String>, flag: &str) -> Result<T, String>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    let raw = iter
        .next()
        .ok_or_else(|| format!("missing value for `{flag}`"))?;
    raw.parse::<T>()
        .map_err(|err| format!("invalid value `{raw}` for `{flag}`: {err}"))
}

#[cfg(feature = "profiling")]
fn print_help() {
    println!("Profiles the per-turn hot path with phase-level and brain-stage timing.");
    println!();
    println!("Usage:");
    println!(
        "  cargo run -p universe --release --features profiling --example profile_turn_path -- [options]"
    );
    println!();
    println!("Options:");
    println!("  --turns <u32>                Number of measured turns (default: 1000)");
    println!("  --warmup-turns <u32>         Warmup turns before reset (default: 200)");
    println!("  --seed <u64>                 Simulation seed (default: 42)");
    println!("  --threads <u32>              Worker threads (default: 8)");
    println!("  --set <key=value>            Override one universe setting");
}

#[cfg(feature = "profiling")]
fn print_report(
    args: &Args,
    sim: &Simulation,
    snapshot: &ProfilingSnapshot,
    wall_elapsed: Duration,
) {
    let tick_ns = snapshot.tick_total.total_ns.max(1);
    let wall_ns = profiling::duration_to_ns(wall_elapsed);

    println!("== universe turn profile ==");
    let settings = sim.settings();
    println!("turns: {}", args.turns);
    println!("warmup_turns: {}", args.warmup_turns);
    println!("seed: {}", args.seed);
    println!(
        "settings: world_width={} num_organisms={} vision_distance={} neurons={} synapses={} runtime_plasticity_enabled={} threads={}",
        settings.environment.world_width,
        settings.environment.num_organisms,
        settings.organism.vision_distance,
        settings.genome.num_neurons,
        settings.genome.num_synapses,
        settings.brain.runtime_plasticity_enabled,
        args.threads,
    );
    println!("wall_time_ms: {:.3}", ns_to_ms(wall_ns));
    println!(
        "avg_wall_us_per_turn: {:.3}",
        wall_ns as f64 / args.turns as f64 / 1_000.0
    );
    println!("universe_ms: {:.3}", ns_to_ms(snapshot.tick_total.total_ns));
    println!(
        "kernel_ms: {:.3}",
        ns_to_ms(wall_ns.saturating_sub(snapshot.tick_total.total_ns))
    );
    println!();

    let mut turn_rows = vec![
        ("intents", snapshot.intents),
        ("commit", snapshot.commit),
        ("reproduction", snapshot.reproduction),
        ("move_resolution", snapshot.move_resolution),
        ("lifecycle", snapshot.lifecycle),
    ];
    turn_rows.sort_by(|a, b| b.1.total_ns.cmp(&a.1.total_ns));

    println!("-- Turn Phase Breakdown (sorted by total time) --");
    println!(
        "{:<24} {:>12} {:>10} {:>14}",
        "phase", "total_ms", "%tick", "avg_us/call"
    );
    for (label, counter) in turn_rows {
        println!(
            "{:<24} {:>12.3} {:>9.2}% {:>14.3}",
            label,
            ns_to_ms(counter.total_ns),
            pct(counter.total_ns, tick_ns),
            avg_us(counter)
        );
    }
    println!();

    println!("-- Brain Totals --");
    println!(
        "{:<24} {:>12} {:>10} {:>14} {:>10}",
        "section", "total_ms", "%intents", "avg_us/call", "calls"
    );
    for (label, counter) in [
        ("evaluate_brain_total", snapshot.brain_eval_total),
        ("apply_plasticity_total", snapshot.brain_plasticity_total),
    ] {
        println!(
            "{:<24} {:>12.3} {:>9.2}% {:>14.3} {:>10}",
            label,
            ns_to_ms(counter.total_ns),
            pct(counter.total_ns, snapshot.intents.total_ns.max(1)),
            avg_us(counter),
            counter.calls
        );
    }
    println!();

    let mut brain_rows = vec![
        ("inter_accumulation", snapshot.brain_inter_accumulation),
        ("action_accumulation", snapshot.brain_action_accumulation),
        (
            "plasticity_inter_tuning",
            snapshot.brain_plasticity_inter_tuning,
        ),
        (
            "plasticity_sensory_tuning",
            snapshot.brain_plasticity_sensory_tuning,
        ),
        ("inter_activation", snapshot.brain_inter_activation),
        (
            "action_activation_resolve",
            snapshot.brain_action_activation_resolve,
        ),
        ("scan_ahead", snapshot.brain_scan_ahead),
        ("sensory_encoding", snapshot.brain_sensory_encoding),
        ("inter_setup", snapshot.brain_inter_setup),
        ("plasticity_setup", snapshot.brain_plasticity_setup),
        ("plasticity_prune", snapshot.brain_plasticity_prune),
    ];
    brain_rows.sort_by(|a, b| b.1.total_ns.cmp(&a.1.total_ns));

    println!("-- Brain Stage Breakdown (sorted by total time) --");
    println!(
        "{:<28} {:>12} {:>10} {:>14} {:>10}",
        "stage", "total_ms", "%brain", "avg_us/call", "calls"
    );
    let brain_total_ns = brain_rows
        .iter()
        .map(|(_, counter)| counter.total_ns)
        .sum::<u64>()
        .max(1);
    for (label, counter) in brain_rows {
        println!(
            "{:<28} {:>12.3} {:>9.2}% {:>14.3} {:>10}",
            label,
            ns_to_ms(counter.total_ns),
            pct(counter.total_ns, brain_total_ns),
            avg_us(counter),
            counter.calls
        );
    }
}

#[cfg(feature = "profiling")]
fn avg_us(counter: PhaseCounterSnapshot) -> f64 {
    if counter.calls == 0 {
        return 0.0;
    }
    counter.total_ns as f64 / counter.calls as f64 / 1_000.0
}

#[cfg(feature = "profiling")]
fn ns_to_ms(ns: u64) -> f64 {
    ns as f64 / 1_000_000.0
}

#[cfg(feature = "profiling")]
fn pct(part: u64, whole: u64) -> f64 {
    if whole == 0 {
        return 0.0;
    }
    part as f64 * 100.0 / whole as f64
}
