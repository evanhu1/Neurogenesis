use crate::parts::{self, Genome as _, Mutation};
use crate::{Genome, OrganismState};
use kernel::{wrap, Space, Vec3, ORGANISM_RADIUS};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

pub struct Splitting;

impl parts::Reproduction for Splitting {
    fn site(parent: &OrganismState, space: &Space, fee: f32) -> Option<Vec3> {
        if parent.energy - fee < parent.genome.body().body_mass as f32 {
            return None;
        }
        [
            Vec3::NEG_X,
            Vec3::Z,
            Vec3::NEG_Z,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::X,
        ]
        .into_iter()
        .map(|local| wrap(parent.position + parent.facing.0 * local, space.width))
        .find(|&position| !space.blocked(position, ORGANISM_RADIUS))
    }

    fn investment(energy: f32) -> f32 {
        energy * 0.5
    }

    fn genome(parent: &OrganismState, seed: u64, mutation: &impl Mutation) -> Genome {
        let mut genome = parent.genome.clone();
        mutation.mutate(&mut genome, &mut mutation_rng(seed, parent));
        genome
    }
}

fn mutation_rng(world_seed: u64, parent: &OrganismState) -> ChaCha8Rng {
    let mut key = [0; 32];
    key[..8].copy_from_slice(b"mutation");
    key[8..16].copy_from_slice(&world_seed.to_le_bytes());
    key[16..24].copy_from_slice(&parent.id.0.to_le_bytes());
    key[24..].copy_from_slice(&parent.reproductions_count.to_le_bytes());
    ChaCha8Rng::from_seed(key)
}
