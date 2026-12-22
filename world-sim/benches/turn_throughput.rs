use criterion::{black_box, criterion_group, criterion_main, Criterion};
use types::WorldConfig;
use world_sim::Simulation;

const TURNS: u32 = 1_000;
const SEED: u64 = 42;

fn throughput(
    c: &mut Criterion,
    config: &WorldConfig,
    name: &str,
    measure: impl Fn(&mut Simulation),
) {
    c.bench_function(name, |b| {
        b.iter_batched(
            || Simulation::new(config.clone(), SEED).expect("simulation init"),
            |mut sim| measure(&mut sim),
            criterion::BatchSize::SmallInput,
        );
    });
}

fn headless(sim: &mut Simulation) {
    sim.advance_n(TURNS);
    black_box(&*sim);
}

fn bench_turns(c: &mut Criterion) {
    let title = format!("turn throughput / {TURNS} turns");
    let mut config = WorldConfig::perf_fixture();
    throughput(
        c,
        &config,
        &format!("{title} (stable workload, seed {SEED})"),
        |sim| {
            for _ in 0..TURNS {
                black_box(sim.tick());
            }
        },
    );
    throughput(
        c,
        &config,
        &format!("{title} headless (advance_n, seed {SEED})"),
        headless,
    );
    config.intent_parallel_threads = 1;
    throughput(
        c,
        &config,
        &format!("{title} single-thread (seed {SEED})"),
        headless,
    );
}

criterion_group!(benches, bench_turns);
criterion_main!(benches);
