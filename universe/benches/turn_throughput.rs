use criterion::{black_box, criterion_group, criterion_main, Criterion};
use kernel::DEFAULT_THREADS;
use universe::{Settings, Simulation};

const TURNS: u32 = 1_000;
const SEED: u64 = 42;

fn throughput(c: &mut Criterion, threads: u32, name: &str, measure: impl Fn(&mut Simulation)) {
    c.bench_function(name, |b| {
        b.iter_batched(
            || {
                let mut sim = Simulation::new(Settings::default(), SEED).expect("simulation init");
                sim.set_threads(threads);
                sim
            },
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
    throughput(
        c,
        DEFAULT_THREADS,
        &format!("{title} (stable workload, seed {SEED})"),
        |sim| {
            for _ in 0..TURNS {
                black_box(sim.tick());
            }
        },
    );
    throughput(
        c,
        DEFAULT_THREADS,
        &format!("{title} headless (advance_n, seed {SEED})"),
        headless,
    );
    throughput(
        c,
        1,
        &format!("{title} single-thread (seed {SEED})"),
        headless,
    );
}

criterion_group!(benches, bench_turns);
criterion_main!(benches);
