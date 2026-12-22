use crate::args::required;
use anyhow::{anyhow, bail, Result};
use kernel::{parse_setting, resolve_settings, rollout, Rollout, Universe};
use serde_json::json;
use std::io::Write;
use universe::{Neurogenesis, Settings};

const DEFAULT_SEEDS: [u64; 4] = [1, 2, 3, 4];
const DEFAULT_TURNS: u64 = 1_500;

pub(super) fn run(args: &[&str], out: &mut impl Write) -> Result<()> {
    let mut seeds = DEFAULT_SEEDS.to_vec();
    let mut turns = DEFAULT_TURNS;
    let mut sets = Vec::new();
    let mut args = args.iter().copied();
    while let Some(arg) = args.next() {
        match arg {
            "--seeds" => {
                seeds = required(&mut args, arg, "a list")?
                    .split(',')
                    .map(|seed| {
                        seed.trim()
                            .parse()
                            .map_err(|_| anyhow!("bad seed `{seed}`"))
                    })
                    .collect::<Result<_>>()?;
            }
            "--to" => turns = required(&mut args, arg, "a turn")?.parse()?,
            "--set" => {
                let setting = required(&mut args, arg, "key=value")?;
                sets.push(parse_setting(setting).ok_or_else(|| anyhow!("--set wants key=value"))?);
            }
            "--json" => {}
            other => bail!("unknown richness arg `{other}`"),
        }
    }
    let settings: Settings = resolve_settings(&sets)?;
    let mut runs: Vec<Rollout> = Vec::with_capacity(seeds.len());
    for batch in seeds.chunks(parallel_rollouts()) {
        runs.extend(std::thread::scope(|scope| {
            let batch: Vec<_> = batch
                .iter()
                .map(|&seed| {
                    let settings = settings.clone();
                    scope.spawn(move || rollout::<Neurogenesis>(settings, seed, turns))
                })
                .collect();
            batch
                .into_iter()
                .map(|run| run.join().expect("rollout"))
                .collect::<Result<Vec<_>, _>>()
        })?);
    }
    let mean = runs.iter().map(|run| run.richness as f64).sum::<f64>() / runs.len() as f64;
    let report = json!({
        "universe": Neurogenesis::NAME,
        "program_bytes": env!("UNIVERSE_BYTES").parse::<u64>()?,
        "richness": mean,
        "turns": turns,
        "overrides": sets.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>(),
        "runs": runs,
    });
    writeln!(out, "{report}").map_err(Into::into)
}

fn parallel_rollouts() -> usize {
    std::thread::available_parallelism().map_or(1, |cores| (cores.get() / 4).max(1))
}
