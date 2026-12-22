use crate::brain::express_genome;
use crate::brain::genome::{generate_seed_genome, mutate_genome};
use crate::{Life, Neurogenesis, OrganismGenome, OrganismState, World};
use kernel::{FoodKind, Newborn, OrganismId, Orientation, Quat, Vec3, ORGANISM_RADIUS};
use rand::Rng;

mod food;
mod organisms;

pub(crate) use food::{leave_corpse, CORPSE_ENERGY_RETENTION};

fn sample_position(rng: &mut impl Rng, width: f32) -> Vec3 {
    Vec3::from_array(std::array::from_fn(|_| rng.random_range(0.0..width)))
}
