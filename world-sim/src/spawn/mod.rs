use crate::space::Body;
use crate::Simulation;
use brain::express_genome;
use brain::genome::{
    generate_seed_genome, mutate_genome, MAX_MUTATED_VISION_DISTANCE, MIN_MUTATED_VISION_DISTANCE,
};
use rand::Rng;
use types::{
    ActionType, FoodId, FoodKind, FoodState, OrganismGenome, OrganismId, OrganismState,
    Orientation, Quat, SpeciesId, Vec3, ORGANISM_RADIUS,
};

mod food;
mod organisms;
mod world;

pub(crate) use food::CORPSE_ENERGY_RETENTION;

fn sample_position(rng: &mut impl Rng, width: f32) -> Vec3 {
    Vec3::from_array(std::array::from_fn(|_| rng.random_range(0.0..width)))
}

struct OrganismSpawnParams {
    species_id: Option<SpeciesId>,
    position: Vec3,
    generation: u64,
    facing: Orientation,
    starting_energy_override: Option<f32>,
}
