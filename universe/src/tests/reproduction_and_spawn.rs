use super::support::*;
use super::*;

#[test]
fn spawn_order_is_deterministic_under_limited_space() {
    let cfg = test_config(2, 3);
    let mut sim = Simulation::new(cfg, 19).expect("simulation should initialize");
    configure_sim(
        &mut sim,
        vec![
            make_organism(0, Vec3::new(0.0, 0.0, 0.0), FORWARD.pitch(-0.8), true, 1.0),
            make_organism(1, Vec3::new(1.0, 0.0, 0.0), POS_Y, false, 10.0),
            make_organism(2, Vec3::new(0.0, 1.0, 0.0), FORWARD, false, 10.0),
        ],
    );

    let delta = tick_once(&mut sim);
    let spawned = &delta.reproduction_events;

    assert_eq!(spawned.len(), 1);
    assert_eq!(spawned[0].parent_id, OrganismId(1));
    assert_eq!(spawned[0].birthplace, Vec3::X + Vec3::Y);
    let child = sim
        .organisms()
        .iter()
        .find(|organism| organism.id == OrganismId(3))
        .expect("first spawn request should reserve the contested position");
    assert_eq!(child.generation, 1);
}

#[test]
fn reproduction_offspring_behavior_starts_from_genome_not_parent_runtime_state() {
    let cfg = test_config(8, 1);
    let mut sim = Simulation::new(cfg, 31).expect("simulation should initialize");
    let mut parent = make_organism(0, Vec3::new(3.0, 3.0, 0.0), FORWARD, true, 10.0);
    let swim = always(Action::Thrust, 2.0);
    let hush = Link {
        from: Sense::Cell1,
        to: Action::Thrust,
        weight: -1e3,
    };
    parent.genome.links = vec![hush, swim, swim];
    parent.life.drives[Action::Cell1 as usize] = 1.0;
    configure_sim(&mut sim, vec![parent]);

    let delta = tick_once(&mut sim);
    let [birth] = delta.reproduction_events[..] else {
        panic!("reproduction spawn should succeed");
    };
    assert_eq!(sim.organisms().len(), 2);

    let moves = move_map(&delta);
    assert_eq!(moves.len(), 1, "parent's memory should hold it still");
    assert_eq!(
        moves.get(&birth.child_id),
        Some(&(Vec3::new(2.0, 3.0, 0.0), Vec3::new(1.0, 3.0, 0.0))),
        "child should swim on its first tick",
    );
}
