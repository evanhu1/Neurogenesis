use super::support::*;
use super::*;
use crate::parts::INTER_NEURON_ID_BASE;

#[test]
fn spawn_order_is_deterministic_under_limited_space() {
    let cfg = test_config(2, 3);
    let mut sim = Simulation::new(cfg, 19).expect("simulation should initialize");
    configure_sim(
        &mut sim,
        vec![
            make_organism(
                0,
                Vec3::new(0.0, 0.0, 0.0),
                FORWARD.pitch(-0.8),
                true,
                false,
                false,
                0.9,
                0,
            ),
            make_organism(
                1,
                Vec3::new(1.0, 0.0, 0.0),
                FORWARD.opposite(),
                false,
                false,
                false,
                0.1,
                0,
            ),
            make_organism(
                2,
                Vec3::new(0.0, 1.0, 0.0),
                FORWARD,
                false,
                false,
                false,
                0.1,
                0,
            ),
        ],
    );

    let (universe, world) = sim.parts_mut();
    let spawned = [
        universe.spawn_offspring(world, 0, None, Vec3::X + Vec3::Y, 100.0),
        universe.spawn_offspring(world, 1, None, Vec3::X + Vec3::Y, 100.0),
    ];

    assert_eq!(spawned.len(), 2);
    assert_eq!(spawned.iter().flatten().count(), 1);
    let child = sim
        .organisms()
        .iter()
        .find(|organism| organism.id == OrganismId(3))
        .expect("first spawn request should reserve the contested position");
    assert_eq!(child.position, Vec3::X + Vec3::Y);
    assert_eq!(child.generation, 1);
}

#[test]
fn reproduction_offspring_behavior_starts_from_genome_not_parent_runtime_state() {
    let cfg = test_config(8, 1);
    let mut sim = Simulation::new(cfg, 31).expect("simulation should initialize");
    let mut parent =
        make_single_action_organism(0, Vec3::new(3.0, 3.0, 0.0), FORWARD, None, 0.8, 500.0);
    parent.genome.brain.inter = vec![HiddenGene {
        bias: 0.9,
        log_time_constant: 0.0,
    }];
    parent.genome.brain.edges = vec![SynapseGene {
        pre_neuron_id: NeuronId(INTER_NEURON_ID_BASE),
        post_neuron_id: action_neuron_id(ActionType::Yaw.index()),
        weight: -1.5,
    }];
    parent.life.brain.inter[0].neuron.activation = 1.0;
    parent.life.brain.inter[0].state = 1.0;
    for action_neuron in &mut parent.life.brain.action {
        action_neuron.activation = f32::from(action_neuron.action_type == ActionType::Thrust);
    }
    configure_sim(&mut sim, vec![parent]);

    let (universe, world) = sim.parts_mut();
    let child_id = universe
        .spawn_offspring(world, 0, None, Vec3::new(2.0, 3.0, 0.0), 250.0)
        .expect("reproduction spawn should succeed");
    assert_eq!(sim.organisms().len(), 2);
    let child_state = sim.organisms().last().unwrap();
    let initial_facing = child_state.facing;

    let delta = tick_once(&mut sim);
    assert!(
        delta.moves.iter().all(|movement| movement.id != child_id),
        "child should turn in place on its first tick",
    );

    let child = sim
        .organisms()
        .iter()
        .find(|organism| organism.id == child_id)
        .expect("spawned child should still exist");
    let yaw = child.life.brain.action[ActionType::Yaw.index()].activation;
    assert!(yaw < 0.0);
    assert_eq!(child.life.last_motors.yaw, yaw);
    assert_eq!(
        child.facing,
        initial_facing.yaw(std::f32::consts::FRAC_PI_4 * yaw)
    );
}
