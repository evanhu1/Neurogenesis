use crate::space::Body;
use crate::Simulation;
use brain::express_genome;
use brain::genome::{generate_seed_genome, mutate_genome};
use rand::Rng;
use types::{
    FoodId, FoodKind, FoodState, OrganismGenome, OrganismId, OrganismOrigin, OrganismState,
    Orientation, Quat, Vec3, ORGANISM_RADIUS,
};

mod food;
mod organisms;

pub(crate) use food::CORPSE_ENERGY_RETENTION;

fn sample_position(rng: &mut impl Rng, width: f32) -> Vec3 {
    Vec3::from_array(std::array::from_fn(|_| rng.random_range(0.0..width)))
}
