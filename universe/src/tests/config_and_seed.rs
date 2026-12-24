use super::support::{saved, stable_test_config, test_genome};
use super::*;

#[test]
fn motor_control_is_deterministic_for_repeated_runs() {
    let mut cfg = stable_test_config();
    cfg.world_width = 30;
    cfg.founders = 120;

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
    cfg.world_width = 24;
    cfg.founders = 32;

    let founder_a = test_genome(&[0.1, -0.2]);
    let founder_b = test_genome(&[0.3, -0.4, 0.5]);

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
    cfg.world_width = 18;
    cfg.founders = 16;

    let founder = test_genome(&[0.0, 0.1, 0.2, 0.3]);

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
