use super::support::*;
use super::*;

#[test]
fn multi_attacker_single_target_uses_confidence_winner() {
    let cfg = test_config(5, 2);
    let mut sim = Simulation::new(cfg, 13).expect("simulation should initialize");
    configure_sim(
        &mut sim,
        vec![
            make_organism(
                0,
                Vec3::new(0.0, 1.0, 0.0),
                FORWARD,
                true,
                false,
                false,
                0.9,
                0,
            ),
            make_organism(
                1,
                Vec3::new(1.0, 0.0, 0.0),
                POS_Y,
                true,
                false,
                false,
                0.1,
                0,
            ),
        ],
    );

    let delta = tick_once(&mut sim);
    let moves = move_map(&delta);
    assert_eq!(moves.len(), 1);
    assert_eq!(
        moves.get(&OrganismId(0)),
        Some(&(Vec3::Y, Vec3::X + Vec3::Y))
    );
}

#[test]
fn multi_attacker_single_target_tie_breaks_by_id() {
    let cfg = test_config(5, 2);
    let mut sim = Simulation::new(cfg, 14).expect("simulation should initialize");
    configure_sim(
        &mut sim,
        vec![
            make_organism(
                0,
                Vec3::new(0.0, 1.0, 0.0),
                FORWARD,
                true,
                false,
                false,
                0.5,
                0,
            ),
            make_organism(
                1,
                Vec3::new(1.0, 0.0, 0.0),
                POS_Y,
                true,
                false,
                false,
                0.5,
                0,
            ),
        ],
    );

    let delta = tick_once(&mut sim);
    let moves = move_map(&delta);
    assert_eq!(moves.len(), 1);
    assert_eq!(
        moves.get(&OrganismId(0)),
        Some(&(Vec3::Y, Vec3::X + Vec3::Y))
    );
}

#[test]
fn attacker_vs_escaping_target_has_no_consumption_when_target_escapes() {
    let cfg = test_config(6, 2);
    let mut sim = Simulation::new(cfg, 15).expect("simulation should initialize");
    configure_sim(
        &mut sim,
        vec![
            make_organism(
                0,
                Vec3::new(1.0, 1.0, 0.0),
                FORWARD,
                true,
                false,
                false,
                0.7,
                0,
            ),
            make_organism(
                1,
                Vec3::new(2.0, 1.0, 0.0),
                FORWARD,
                true,
                false,
                false,
                0.6,
                0,
            ),
        ],
    );

    let delta = tick_once(&mut sim);
    let moves = move_map(&delta);
    assert_eq!(moves.get(&OrganismId(0)), None);
    assert_eq!(
        moves.get(&OrganismId(1)),
        Some(&(Vec3::new(2.0, 1.0, 0.0), Vec3::new(3.0, 1.0, 0.0)))
    );
    assert_eq!(delta.metrics.consumptions_last_turn, 0);
    assert!(sim
        .organisms
        .iter()
        .any(|organism| organism.id == OrganismId(1)));
}

#[test]
fn food_ecology_cycles_consumption_and_regrowth_on_fertile_site() {
    let mut cfg = test_config(6, 1);
    cfg.food_regrowth_interval = 2;
    cfg.food_regrowth_jitter = 0;

    let mut sim = Simulation::new(cfg, 102).expect("simulation should initialize");
    configure_sim(
        &mut sim,
        vec![make_single_action_organism(
            0,
            Vec3::new(1.0, 1.0, 0.0),
            FORWARD,
            ActionType::Eat,
            0.9,
            100.0,
        )],
    );

    let target = Vec3::new(2.0, 1.0, 0.0);
    plant(&mut sim, target);
    let mut regrowths = 0;
    for _ in 0..8 {
        let delta = tick_once(&mut sim);
        regrowths += delta
            .food_spawned
            .iter()
            .filter(|food| food.position == target && food.kind == types::FoodKind::Plant)
            .count();
    }

    let eater = sim
        .organisms
        .iter()
        .find(|organism| organism.id == OrganismId(0))
        .expect("organism should survive ecology cycle");
    assert!(
        eater.consumptions_count >= 2,
        "ecology cycle should let the same fertile site feed repeated consumptions",
    );
    assert!(
        regrowths >= 2,
        "ecology cycle should regrow food on the fertile site multiple times",
    );
}

#[test]
fn move_resolution_blocks_walls() {
    let cfg = test_config(5, 1);
    let mut sim = Simulation::new(cfg, 203).expect("simulation should initialize");
    configure_sim(
        &mut sim,
        vec![make_organism(
            0,
            Vec3::new(1.0, 1.0, 0.0),
            FORWARD,
            true,
            false,
            false,
            0.9,
            0,
        )],
    );

    let wall = Vec3::new(2.0, 1.0, 0.0);
    terrain(&mut sim, wall, TerrainType::Mountain);
    let delta = tick_once(&mut sim);
    assert!(delta.moves.is_empty(), "wall should block movement");
    assert!(sim.space.wall_at(wall, ORGANISM_RADIUS));
    let organism = sim
        .organisms
        .iter()
        .find(|item| item.id == OrganismId(0))
        .expect("organism should exist");
    assert_eq!(organism.position, Vec3::new(1.0, 1.0, 0.0));
}

#[test]
fn moving_onto_spikes_applies_same_tick_health_damage() {
    let cfg = test_config(5, 1);
    let mut sim = Simulation::new(cfg, 2031).expect("simulation should initialize");
    configure_sim(
        &mut sim,
        vec![make_organism(
            0,
            Vec3::new(1.0, 1.0, 0.0),
            FORWARD,
            true,
            false,
            false,
            0.9,
            50.0,
        )],
    );
    terrain(&mut sim, Vec3::new(2.0, 1.0, 0.0), TerrainType::Spikes);

    let delta = tick_once(&mut sim);
    assert_eq!(
        move_map(&delta).get(&OrganismId(0)),
        Some(&(Vec3::new(1.0, 1.0, 0.0), Vec3::new(2.0, 1.0, 0.0)))
    );
    let organism = sim
        .organisms
        .iter()
        .find(|item| item.id == OrganismId(0))
        .expect("organism should survive spike damage");
    assert_eq!(organism.position, Vec3::new(2.0, 1.0, 0.0));
    assert_eq!(organism.damage_taken_last_turn, 5.0);
    assert_eq!(organism.health, 45.0);
}

#[test]
fn eat_only_interacts_with_food() {
    let cfg = test_config(5, 2);
    let mut sim = Simulation::new(cfg, 204).expect("simulation should initialize");
    configure_sim(
        &mut sim,
        vec![
            make_single_action_organism(
                0,
                Vec3::new(1.0, 1.0, 0.0),
                FORWARD,
                ActionType::Eat,
                0.9,
                50.0,
            ),
            make_single_action_organism(
                1,
                Vec3::new(2.0, 1.0, 0.0),
                FORWARD,
                ActionType::Idle,
                0.1,
                50.0,
            ),
        ],
    );

    let delta = tick_once(&mut sim);
    assert_eq!(delta.metrics.consumptions_last_turn, 0);
    let prey = sim
        .organisms
        .iter()
        .find(|organism| organism.id == OrganismId(1))
        .expect("prey should still exist");
    assert_eq!(prey.damage_taken_last_turn, 0.0);
}

#[test]
fn attack_only_interacts_with_organisms_and_kills_on_success() {
    let cfg = test_config(5, 2);
    let mut sim = Simulation::new(cfg, 205).expect("simulation should initialize");
    let mut predator = make_single_action_organism(
        0,
        Vec3::new(1.0, 1.0, 0.0),
        FORWARD,
        ActionType::Attack,
        0.9,
        50.0,
    );
    predator.max_health = 500.0;
    let mut prey = make_single_action_organism(
        1,
        Vec3::new(2.0, 1.0, 0.0),
        FORWARD,
        ActionType::Idle,
        0.1,
        50.0,
    );
    prey.max_health = 100.0;
    // Attacks deal 50% of max_health per hit. Drop the prey low enough that
    // one successful strike is lethal (damage caps at current health), so the
    // test exercises the kill/corpse path in a single tick.
    prey.health = 1.0;
    configure_sim(&mut sim, vec![predator, prey]);

    let delta = tick_once(&mut sim);
    assert_eq!(delta.metrics.predations_last_turn, 1);
    assert!(sim
        .organisms
        .iter()
        .all(|organism| organism.id != OrganismId(1)));
}

#[test]
fn lethal_attack_spawns_corpse_food_without_feeding_attacker() {
    let cfg = test_config(5, 2);
    let mut sim = Simulation::new(cfg, 206).expect("simulation should initialize");
    let mut prey = make_single_action_organism(
        1,
        Vec3::new(2.0, 1.0, 0.0),
        FORWARD,
        ActionType::Idle,
        0.1,
        50.0,
    );
    prey.health = 5.0;
    prey.max_health = 50.0;
    let mut predator = make_single_action_organism(
        0,
        Vec3::new(1.0, 1.0, 0.0),
        FORWARD,
        ActionType::Attack,
        0.9,
        50.0,
    );
    predator.max_health = 500.0;
    configure_sim(&mut sim, vec![predator, prey]);

    let delta = tick_once(&mut sim);
    assert_eq!(delta.metrics.predations_last_turn, 1);
    assert_eq!(delta.metrics.consumptions_last_turn, 0);
    assert!(sim
        .organisms
        .iter()
        .all(|organism| organism.id != OrganismId(1)));
    assert!(delta
        .food_spawned
        .iter()
        .any(|food| food.kind == types::FoodKind::Corpse
            && food.position == Vec3::new(2.0, 1.0, 0.0)));
}
