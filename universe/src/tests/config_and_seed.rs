use super::support::{saved, stable_test_config, test_genome};
use super::*;

#[test]
fn motor_control_is_deterministic_for_repeated_runs() {
    let mut cfg = stable_test_config();
    cfg.environment.world_width = 30;
    cfg.environment.num_organisms = 120;

    let mut run_a = Simulation::new(cfg.clone(), 2026).expect("simulation should initialize");
    let mut run_b = Simulation::new(cfg, 2026).expect("simulation should initialize");

    for _ in 0..25 {
        let _ = run_a.tick();
        let _ = run_b.tick();
    }

    assert_eq!(saved(&run_a), saved(&run_b));
}

#[test]
fn founder_genome_pool_init_reset_and_replay_are_deterministic() {
    let mut cfg = stable_test_config();
    cfg.environment.world_width = 24;
    cfg.environment.num_organisms = 32;

    let mut founder_a = test_genome();
    founder_a.brain.inter = vec![
        HiddenGene {
            bias: 0.1,
            log_time_constant: 0.0,
        },
        HiddenGene {
            bias: -0.2,
            log_time_constant: 0.2,
        },
    ];

    let mut founder_b = founder_a.clone();
    founder_b.brain.inter = vec![
        HiddenGene {
            bias: 0.3,
            log_time_constant: 0.0,
        },
        HiddenGene {
            bias: -0.4,
            log_time_constant: 0.1,
        },
        HiddenGene {
            bias: 0.5,
            log_time_constant: 0.2,
        },
    ];

    let founder_genome_pool = vec![founder_a.clone(), founder_b.clone()];
    let mut run = Simulation::with_founders(cfg.clone(), 2026, founder_genome_pool.clone())
        .expect("simulation should initialize");
    let mut replay = Simulation::with_founders(cfg, 2026, founder_genome_pool)
        .expect("simulation should initialize");
    let initial_snapshot = saved(&run);

    assert_eq!(initial_snapshot, saved(&replay));
    assert!(run
        .organisms()
        .iter()
        .all(|organism| { organism.genome == founder_a || organism.genome == founder_b }));

    run.advance_n(12);
    replay.advance_n(12);
    let replay_snapshot = saved(&run);
    assert_eq!(replay_snapshot, saved(&replay));

    run.reset(2026).expect("simulation should reset");
    assert_eq!(saved(&run), initial_snapshot);

    run.advance_n(12);
    assert_eq!(saved(&run), replay_snapshot);
}

#[test]
fn reset_preserves_founder_genome_pool_bootstrap_behavior() {
    let mut cfg = stable_test_config();
    cfg.environment.world_width = 18;
    cfg.environment.num_organisms = 16;

    let mut founder = test_genome();
    founder.brain.inter = vec![
        HiddenGene {
            bias: 0.0,
            log_time_constant: 0.0,
        },
        HiddenGene {
            bias: 0.1,
            log_time_constant: 0.1,
        },
        HiddenGene {
            bias: 0.2,
            log_time_constant: 0.2,
        },
        HiddenGene {
            bias: 0.3,
            log_time_constant: 0.3,
        },
    ];

    let mut sim = Simulation::with_founders(cfg, 99, vec![founder.clone()])
        .expect("simulation should initialize");
    let initial_snapshot = saved(&sim);

    sim.advance_n(10);
    sim.reset(99).expect("simulation should reset");

    assert_eq!(saved(&sim), initial_snapshot);
    assert!(sim
        .organisms()
        .iter()
        .all(|organism| organism.genome == founder));
}

#[test]
fn higher_food_fertility_threshold_reduces_initial_plant_supply() {
    let mut dense_cfg = stable_test_config();
    dense_cfg.environment.world_width = 48;
    dense_cfg.environment.num_organisms = 1;
    dense_cfg.environment.food_fertility_threshold = 0.6;

    let mut sparse_cfg = dense_cfg.clone();
    sparse_cfg.environment.food_fertility_threshold = 0.9;

    let dense = Simulation::new(dense_cfg, 2026).expect("simulation should initialize");
    let sparse = Simulation::new(sparse_cfg, 2026).expect("simulation should initialize");

    let dense_food = dense.items().len();
    let sparse_food = sparse.items().len();

    assert!(
        sparse_food < dense_food,
        "raising the fertility threshold should reduce initial plant supply: dense={dense_food} sparse={sparse_food}"
    );
}

#[test]
fn stronger_food_fertility_jitter_reduces_initial_plant_supply() {
    let mut baseline_cfg = stable_test_config();
    baseline_cfg.environment.world_width = 48;
    baseline_cfg.environment.num_organisms = 1;
    baseline_cfg.environment.food_fertility_threshold = 0.6;
    baseline_cfg.environment.food_fertility_jitter_strength = 1.0;

    let mut patchy_cfg = baseline_cfg.clone();
    patchy_cfg.environment.food_fertility_jitter_strength = 2.0;

    let baseline = Simulation::new(baseline_cfg, 2026).expect("simulation should initialize");
    let patchy = Simulation::new(patchy_cfg, 2026).expect("simulation should initialize");

    let baseline_food = baseline.items().len();
    let patchy_food = patchy.items().len();

    assert!(
        patchy_food < baseline_food,
        "raising fertility jitter strength should reduce initial plant supply: baseline={baseline_food} patchy={patchy_food}"
    );
}
