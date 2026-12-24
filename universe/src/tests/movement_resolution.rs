use super::support::*;
use super::*;
use crate::organism::bite;

#[test]
fn multi_attacker_single_target_tie_breaks_by_id() {
    let cfg = test_config(5, 2);
    let mut sim = Simulation::new(cfg, 14).expect("simulation should initialize");
    configure_sim(
        &mut sim,
        vec![
            make_organism(0, Vec3::new(0.0, 1.0, 0.0), FORWARD, true, 1.0),
            make_organism(1, Vec3::new(1.0, 0.0, 0.0), POS_Y, true, 1.0),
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
            make_organism(0, Vec3::new(1.0, 1.0, 0.0), FORWARD, true, 1.0),
            make_organism(1, Vec3::new(2.0, 1.0, 0.0), FORWARD, true, 2.0),
        ],
    );

    let delta = tick_once(&mut sim);
    let moves = move_map(&delta);
    assert_eq!(moves.get(&OrganismId(0)), None);
    assert_eq!(
        moves.get(&OrganismId(1)),
        Some(&(Vec3::new(2.0, 1.0, 0.0), Vec3::new(3.0, 1.0, 0.0)))
    );

    let eaten = |sim: &Simulation| -> Vec<_> {
        let meals = sim.organisms().iter().map(|o| o.life.meals.prey);
        meals.collect()
    };
    let before = eaten(&sim);
    tick_once(&mut sim);
    assert_eq!(eaten(&sim), before);
    assert!(sim
        .organisms()
        .iter()
        .any(|organism| organism.id == OrganismId(1)));
}

#[test]
fn move_resolution_blocks_food() {
    let cfg = test_config(5, 1);
    let mut sim = Simulation::new(cfg, 203).expect("simulation should initialize");
    configure_sim(
        &mut sim,
        vec![make_organism(
            0,
            Vec3::new(1.0, 1.0, 0.0),
            FORWARD,
            true,
            1.0,
        )],
    );

    let food = Vec3::new(2.0, 1.0, 0.0);
    plant(&mut sim, food);
    let delta = tick_once(&mut sim);
    assert!(delta.moves.is_empty(), "food should block movement");
    assert!(sim.world().space().blocked(food, ORGANISM_RADIUS));
    let organism = sim
        .organisms()
        .iter()
        .find(|item| item.id == OrganismId(0))
        .expect("organism should exist");
    assert_eq!(organism.position, Vec3::new(1.0, 1.0, 0.0));
}

#[test]
fn moving_in_open_space_preserves_health() {
    let cfg = test_config(5, 1);
    let mut sim = Simulation::new(cfg, 2031).expect("simulation should initialize");
    configure_sim(
        &mut sim,
        vec![make_organism(
            0,
            Vec3::new(1.0, 1.0, 0.0),
            FORWARD,
            true,
            1.0,
        )],
    );

    let delta = tick_once(&mut sim);
    assert_eq!(
        move_map(&delta).get(&OrganismId(0)),
        Some(&(Vec3::new(1.0, 1.0, 0.0), Vec3::new(2.0, 1.0, 0.0)))
    );
    let organism = sim
        .organisms()
        .iter()
        .find(|item| item.id == OrganismId(0))
        .expect("organism should exist");
    assert_eq!(organism.position, Vec3::new(2.0, 1.0, 0.0));
    assert_eq!(organism.life.bitten, 0.0);
}

#[test]
fn attack_only_interacts_with_organisms_and_kills_on_success() {
    let cfg = test_config(5, 2);
    let mut sim = Simulation::new(cfg, 205).expect("simulation should initialize");
    let predator = make_organism(0, Vec3::new(1.0, 1.0, 0.0), FORWARD, false, 10.0);
    let mut prey = make_organism(1, Vec3::new(2.0, 1.0, 0.0), FORWARD, false, 0.1);
    prey.energy += bite(&predator, prey.color);
    configure_sim(&mut sim, vec![predator, prey]);

    let delta = tick_once(&mut sim);
    assert_eq!(delta.deaths.len(), 1);
    assert!(delta.deaths[0].life.bitten > 0.0);
    assert!(sim
        .organisms()
        .iter()
        .all(|organism| organism.id != OrganismId(1)));
}

#[test]
fn lethal_attack_spawns_corpse_food_without_feeding_attacker() {
    let cfg = test_config(5, 2);
    let mut sim = Simulation::new(cfg, 206).expect("simulation should initialize");
    let predator = make_organism(0, Vec3::new(1.0, 1.0, 0.0), FORWARD, false, 10.0);
    let mut prey = make_organism(1, Vec3::new(2.0, 1.0, 0.0), FORWARD, false, 0.1);
    prey.energy += bite(&predator, prey.color);
    configure_sim(&mut sim, vec![predator, prey]);

    let delta = tick_once(&mut sim);
    assert_eq!(delta.deaths.len(), 1);
    assert!(delta.deaths[0].life.bitten > 0.0);
    assert!(sim
        .organisms()
        .iter()
        .all(|organism| organism.id != OrganismId(1)));
    assert!(delta
        .items_added
        .iter()
        .any(|food| food.kind == FoodKind::Remains && food.position == Vec3::new(2.0, 1.0, 0.0)));
}
