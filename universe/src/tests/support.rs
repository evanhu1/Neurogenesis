use super::*;
use crate::organism::{newborn, RIPE};

pub(crate) fn stable_test_config() -> Settings {
    Settings {
        world_width: 10,
        founders: 10,
        blooms: 5,
        matter: 100_000.0,
    }
}

pub(crate) fn test_config(world_width: u32, founders: u32) -> Settings {
    Settings {
        world_width,
        founders,
        ..stable_test_config()
    }
}

pub(crate) fn always(to: Action, weight: f32) -> Link {
    Link {
        from: Sense::Always,
        to,
        weight,
    }
}

pub(crate) fn test_genome(weights: &[f32]) -> Genome {
    let links = weights.iter().zip(Action::VARIANTS);
    Genome {
        links: links.map(|(&weight, &to)| always(to, weight)).collect(),
    }
}

pub(crate) fn make_organism(
    id: u64,
    position: Vec3,
    facing: Orientation,
    wants_move: bool,
    size: f32,
) -> OrganismState {
    let thrust = if wants_move { 1.0 } else { -1.0 };
    let genome = Genome {
        links: vec![always(Action::Thrust, thrust)],
    };
    let newborn = newborn(genome, position, facing, 0.5 * RIPE);
    OrganismState {
        id: OrganismId(id),
        position,
        generation: 0,
        age_turns: 0,
        facing,
        energy: size * newborn.energy,
        reproductions_count: 0,
        color: newborn.color,
        genome: newborn.genome,
        life: newborn.life,
    }
}

pub(crate) fn configure_sim(sim: &mut Simulation, mut organisms: Vec<OrganismState>) {
    organisms.sort_by_key(|organism| organism.id);
    sim.world_mut()
        .replace_bodies(organisms, Vec::new())
        .expect("test bodies should not overlap");
}

pub(super) const FORWARD: Orientation = Orientation(Quat::IDENTITY);
pub(super) const POS_Y: Orientation = Orientation(Quat::from_xyzw(0.5, 0.5, 0.5, 0.5));

pub(crate) fn plant(sim: &mut Simulation, position: Vec3) {
    let energy = 0.01 * sim.settings().matter;
    sim.world_mut()
        .place(position, energy, FoodKind::Plankton, hue(0.0));
}

pub(crate) fn saved(sim: &Simulation) -> Vec<u8> {
    let mut bytes = Vec::new();
    sim.save(&mut bytes).expect("simulation should serialize");
    bytes
}

pub(crate) fn tick_once(sim: &mut Simulation) -> TickDelta {
    sim.tick()
}

pub(crate) fn move_map(delta: &TickDelta) -> HashMap<OrganismId, (Vec3, Vec3)> {
    delta
        .moves
        .iter()
        .map(|movement| (movement.id, (movement.from, movement.to)))
        .collect()
}

pub(crate) fn assert_no_overlap(sim: &Simulation) {
    sim.validate_state()
        .expect("all bodies have disjoint volumes and the index matches live bodies");
}
