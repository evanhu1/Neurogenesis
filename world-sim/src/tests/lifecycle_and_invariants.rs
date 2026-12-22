use super::support::*;
use super::*;

#[test]
fn state_invariants_hold_across_multi_turn_mixed_ecology_and_spawn_flow() {
    let mut cfg = test_config(8, 5);
    cfg.food_regrowth_interval = 2;
    cfg.food_regrowth_jitter = 0;

    let mut sim = Simulation::new(cfg, 20).expect("simulation should initialize");
    configure_sim(
        &mut sim,
        vec![
            make_single_action_organism(
                0,
                Vec3::new(1.0, 1.0, 0.0),
                FORWARD,
                ActionType::Forward,
                0.9,
                100.0,
            ),
            make_single_action_organism(
                1,
                Vec3::new(5.0, 3.0, 0.0),
                FORWARD,
                ActionType::Attack,
                0.9,
                100.0,
            ),
            {
                let mut prey = make_single_action_organism(
                    2,
                    Vec3::new(6.0, 3.0, 0.0),
                    FORWARD.opposite(),
                    ActionType::Idle,
                    0.1,
                    100.0,
                );
                prey.health = 20.0;
                prey.max_health = 100.0;
                prey
            },
            make_single_action_organism(
                3,
                Vec3::new(1.0, 4.0, 0.0),
                FORWARD,
                ActionType::Eat,
                0.9,
                100.0,
            ),
            make_single_action_organism(
                4,
                Vec3::new(4.0, 5.0, 0.0),
                FORWARD,
                ActionType::Reproduce,
                0.9,
                900.0,
            ),
        ],
    );

    terrain(&mut sim, Vec3::new(3.0, 1.0, 0.0), TerrainType::Mountain);
    terrain(&mut sim, Vec3::new(2.0, 1.0, 0.0), TerrainType::Spikes);
    plant(&mut sim, Vec3::new(2.0, 4.0, 0.0));
    sim.validate_state()
        .expect("mixed scenario should start from a valid state");

    let mut saw_predation = false;
    let mut saw_consumption = false;
    let mut saw_reproduction = false;
    for _ in 0..10 {
        let delta = tick_once(&mut sim);
        saw_predation |= delta.metrics.predations_last_turn > 0;
        saw_consumption |= delta.metrics.consumptions_last_turn > 0;
        saw_reproduction |= delta.metrics.reproductions_last_turn > 0;
        sim.validate_state()
            .expect("mixed scenario should preserve simulation invariants");
        assert_no_overlap(&sim);
    }

    assert!(saw_predation, "scenario should exercise predation");
    assert!(saw_consumption, "scenario should exercise food consumption");
    assert!(saw_reproduction, "scenario should exercise reproduction");
}

#[test]
fn targeted_complex_resolution_snapshot_is_deterministic() {
    let cfg = test_config(6, 4);

    let scenario = vec![
        make_organism(
            0,
            Vec3::new(1.0, 1.0, 0.0),
            FORWARD,
            true,
            false,
            false,
            0.9,
            1,
        ),
        make_organism(
            1,
            Vec3::new(2.0, 1.0, 0.0),
            POS_Y,
            true,
            false,
            false,
            0.7,
            0,
        ),
        make_organism(
            2,
            Vec3::new(2.0, 2.0, 0.0),
            FORWARD.opposite(),
            true,
            false,
            false,
            0.6,
            1,
        ),
        make_organism(
            3,
            Vec3::new(1.0, 2.0, 0.0),
            FORWARD.pitch(-0.8),
            true,
            false,
            false,
            0.8,
            0,
        ),
    ];

    let mut a = Simulation::new(cfg.clone(), 21).expect("simulation should initialize");
    configure_sim(&mut a, scenario.clone());
    a.advance_n(3);
    let a_snapshot = serde_json::to_string(&a.snapshot()).expect("serialize snapshot");

    let mut b = Simulation::new(cfg, 21).expect("simulation should initialize");
    configure_sim(&mut b, scenario);
    b.advance_n(3);
    let b_snapshot = serde_json::to_string(&b.snapshot()).expect("serialize snapshot");

    assert_eq!(a_snapshot, b_snapshot);
}
