use super::*;
use crate::metabolism::refresh_base_metabolic_cost;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

const FOUNDER_PLACEMENT_ATTEMPTS: usize = 64;

fn mutation_rng(world_seed: u64, parent: &OrganismState) -> ChaCha8Rng {
    let mut key = [0; 32];
    key[..8].copy_from_slice(b"mutation");
    key[8..16].copy_from_slice(&world_seed.to_le_bytes());
    key[16..24].copy_from_slice(&parent.id.0.to_le_bytes());
    key[24..].copy_from_slice(&parent.reproductions_count.to_le_bytes());
    ChaCha8Rng::from_seed(key)
}

impl Neurogenesis {
    pub(crate) fn spawn_offspring(
        &self,
        world: &mut World,
        parent_idx: usize,
        position: Vec3,
        energy: f32,
    ) -> Option<OrganismId> {
        if world.space().blocked(position, ORGANISM_RADIUS) {
            return None;
        }
        let parent = &world.organisms()[parent_idx];
        let mut genome = parent.genome.clone();
        let facing = parent.facing.opposite();
        let evolution = &self.settings.evolution;
        if evolution.global_mutation_rate_modifier > 0.0 {
            mutate_genome(
                &mut genome,
                evolution,
                &mut mutation_rng(world.seed(), parent),
            );
        }
        let child = self.develop(genome, position, facing, energy);
        Some(world.birth(parent_idx, child))
    }

    pub(crate) fn spawn_initial_population(&self, world: &mut World, founders: &[OrganismGenome]) {
        let mut placement = ChaCha8Rng::seed_from_u64(world.seed());
        placement.set_stream(u64::from_le_bytes(*b"position"));
        let mut genetics = ChaCha8Rng::seed_from_u64(world.seed());
        genetics.set_stream(u64::from_le_bytes(*b"founders"));
        for _ in 0..self.settings.num_organisms {
            let Some(position) = (0..FOUNDER_PLACEMENT_ATTEMPTS)
                .map(|_| sample_position(&mut placement, world.width()))
                .find(|&p| !world.space().blocked(p, ORGANISM_RADIUS))
            else {
                continue;
            };
            let genome = if founders.is_empty() {
                generate_seed_genome(&self.settings.seed, &mut genetics)
            } else {
                founders[genetics.random_range(0..founders.len())].clone()
            };
            let facing = random_facing(&mut placement);
            let energy = genome.lifecycle.body_mass as f32;
            world.found(self.develop(genome, position, facing, energy));
        }
    }

    fn develop(
        &self,
        genome: OrganismGenome,
        position: Vec3,
        facing: Orientation,
        energy: f32,
    ) -> Newborn<OrganismGenome, Life> {
        let mut life = Life::new(&genome, express_genome(&genome));
        let coeff = self.settings.body_mass_metabolic_cost_coeff;
        refresh_base_metabolic_cost(&mut life, coeff);
        Newborn {
            position,
            facing,
            energy,
            color: genome.lifecycle.body_color,
            genome,
            life,
        }
    }
}

fn random_facing(rng: &mut impl Rng) -> Orientation {
    let u = rng.random::<f32>();
    let (a, b) = (rng.random::<f32>() * std::f32::consts::TAU).sin_cos();
    let (c, d) = (rng.random::<f32>() * std::f32::consts::TAU).sin_cos();
    let s = (1.0 - u).sqrt();
    let t = u.sqrt();
    Orientation(Quat::from_xyzw(a * s, b * s, c * t, d * t).normalize())
}
