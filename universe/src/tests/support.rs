use super::*;

pub(crate) fn stable_test_config() -> Settings {
    test_config(10)
}

pub(crate) fn test_config(world_width: u32) -> Settings {
    Settings {
        world_width,
        ..Settings::default()
    }
}

pub(crate) fn genome(weights: &[(Sense, Action, f32)]) -> Genome {
    let mut genome = Genome::default();
    for &(from, to, weight) in weights {
        genome.weights[to as usize][from as usize] = weight;
    }
    genome
}

pub(crate) fn test_genome(weights: &[f32]) -> Genome {
    let weights = weights.iter().zip(Action::VARIANTS);
    let links = weights.map(|(&weight, &to)| (Sense::Cell1, to, weight));
    genome(&links.collect::<Vec<_>>())
}

pub(crate) fn make_organism(
    id: u64,
    position: Vec3,
    facing: Vec3,
    wants_move: bool,
    size: f32,
) -> OrganismState {
    let thrust = if wants_move { 1.0 } else { -1.0 };
    let mut life = Life::default();
    life.drives[Action::Cell1 as usize] = 1.0;
    OrganismState {
        id: OrganismId(id),
        position,
        generation: 0,
        age_turns: 0,
        facing,
        energy: 0.5 * size,
        reproductions_count: 0,
        genome: genome(&[
            (Sense::Cell1, Action::Thrust, thrust),
            (Sense::Cell1, Action::Cell1, 1.0),
        ]),
        life,
    }
}

pub(crate) fn configure_sim(sim: &mut Simulation, mut organisms: Vec<OrganismState>) {
    organisms.sort_by_key(|organism| organism.id);
    sim.world_mut()
        .replace_organisms(organisms)
        .expect("test bodies should not overlap");
}

pub(super) const FORWARD: Vec3 = Vec3::X;
pub(super) const POS_Y: Vec3 = Vec3::Y;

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
