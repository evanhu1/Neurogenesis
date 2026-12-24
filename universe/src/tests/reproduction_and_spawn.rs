use super::support::*;
use super::*;

#[test]
fn spawn_order_is_deterministic_under_limited_space() {
    let spawned = || {
        let mut sim = Simulation::new(test_config(2), 19).expect("simulation should initialize");
        configure_sim(
            &mut sim,
            vec![
                make_organism(0, Vec3::new(0.0, 0.0, 0.0), FORWARD, true, 1.0),
                make_organism(1, Vec3::new(1.0, 0.0, 0.0), POS_Y, false, 10.0),
                make_organism(2, Vec3::new(0.0, 1.0, 0.0), FORWARD, false, 10.0),
            ],
        );
        let delta = tick_once(&mut sim);
        assert_no_overlap(&sim);
        delta.reproduction_events
    };

    let births = spawned();
    assert!(!births.is_empty());
    assert!(births.is_sorted_by_key(|birth| (birth.parent_id, birth.child_id)));
    assert_eq!(births, spawned());
}

#[test]
fn reproduction_offspring_behavior_starts_from_genome_not_parent_runtime_state() {
    let mut sim = Simulation::new(test_config(8), 31).expect("simulation should initialize");
    let mut parent = make_organism(0, Vec3::new(3.0, 3.0, 0.0), FORWARD, true, 2.0);
    parent.genome = genome(&[
        (Sense::Always, Action::Thrust, 4.0),
        (Sense::Cell1, Action::Thrust, -1e3),
        (Sense::Cell1, Action::Cell1, 1.0),
    ]);
    parent.life.drives[Action::Cell1 as usize] = 1.0;
    configure_sim(&mut sim, vec![parent]);

    let delta = tick_once(&mut sim);
    let [birth] = delta.reproduction_events[..] else {
        panic!("reproduction spawn should succeed");
    };
    assert_eq!(sim.organisms().len(), 2);
    assert!(
        delta.moves.is_empty(),
        "parent's memory should hold it still"
    );

    let moves = move_map(&tick_once(&mut sim));
    assert_eq!(moves.len(), 1, "parent's memory should hold it still");
    assert!(
        moves.contains_key(&birth.child_id),
        "child should swim on its first turn",
    );
}
