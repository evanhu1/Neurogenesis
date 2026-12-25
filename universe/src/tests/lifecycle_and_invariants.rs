use super::support::*;
use super::*;

#[test]
fn state_invariants_hold_across_multi_turn_mixed_ecology_and_spawn_flow() {
    let cfg = Settings {
        matter: 1.0,
        ..test_config(8)
    };

    let mut sim = Simulation::new(cfg, 20).expect("simulation should initialize");
    configure_sim(
        &mut sim,
        vec![
            make_organism(0, Vec3::new(1.0, 1.0, 0.0), FORWARD, true, 1.0),
            make_organism(1, Vec3::new(5.0, 3.0, 0.0), FORWARD, false, 10.0),
            make_organism(2, Vec3::new(6.0, 3.0, 0.0), -FORWARD, false, 1.0),
            make_organism(3, Vec3::new(1.0, 4.0, 0.0), FORWARD, false, 10.0),
            make_organism(4, Vec3::new(4.0, 5.0, 0.0), FORWARD, false, 10.0),
            make_organism(5, Vec3::new(4.0, 6.5, 0.0), FORWARD, false, 10.0),
        ],
    );

    sim.validate_state()
        .expect("mixed scenario should start from a valid state");

    let mut saw_predation = false;
    let mut saw_consumption = false;
    let mut saw_reproduction = false;
    for _ in 0..10 {
        let delta = tick_once(&mut sim);
        saw_predation |= delta.deaths.iter().any(|o| o.life.wound > 0.0);
        saw_consumption |= sim.organisms().iter().any(|o| o.life.meals.water > 0.0);
        saw_reproduction |= !delta.reproduction_events.is_empty();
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
    let cfg = test_config(6);

    let scenario = vec![
        make_organism(0, Vec3::new(1.0, 1.0, 0.0), FORWARD, true, 1.0),
        make_organism(1, Vec3::new(2.0, 1.0, 0.0), POS_Y, true, 10.0),
        make_organism(2, Vec3::new(2.0, 2.0, 0.0), -FORWARD, true, 1.0),
        make_organism(
            3,
            Vec3::new(1.0, 2.0, 0.0),
            (FORWARD - POS_Y).normalize(),
            true,
            10.0,
        ),
    ];

    let mut a = Simulation::new(cfg.clone(), 21).expect("simulation should initialize");
    configure_sim(&mut a, scenario.clone());
    a.advance_n(3);
    let a_snapshot = saved(&a);

    let mut b = Simulation::new(cfg, 21).expect("simulation should initialize");
    configure_sim(&mut b, scenario);
    b.advance_n(3);
    let b_snapshot = saved(&b);

    assert_eq!(a_snapshot, b_snapshot);
}

#[test]
fn senses_and_actions_end_with_the_same_cells() {
    let senses = &Sense::VARIANTS[Sense::Cell1 as usize..];
    let actions = &Action::VARIANTS[Action::Cell1 as usize..];
    assert_eq!(format!("{senses:?}"), format!("{actions:?}"));
}
