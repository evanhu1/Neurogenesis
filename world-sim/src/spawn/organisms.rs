use super::*;
use crate::metabolism::refresh_organism_base_metabolic_cost;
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

impl Simulation {
    pub(crate) fn spawn_offspring(
        &mut self,
        parent_idx: usize,
        position: Vec3,
        energy: f32,
    ) -> Option<OrganismId> {
        if self.space.blocked(position, ORGANISM_RADIUS) {
            return None;
        }
        let parent = &self.organisms[parent_idx];
        let mut genome = parent.genome.clone();
        let facing = parent.facing.opposite();
        let origin = OrganismOrigin::Offspring {
            species_id: parent.species_id,
            generation: parent.generation.saturating_add(1),
            energy,
        };
        if self.config.evolution.global_mutation_rate_modifier > 0.0 {
            mutate_genome(
                &mut genome,
                &self.config.evolution,
                &mut mutation_rng(self.seed, parent),
            );
        }
        let child = self.build_organism(genome, position, facing, origin);
        let id = child.id;
        self.add_organism(child);
        Some(id)
    }

    pub(crate) fn spawn_initial_population(&mut self) {
        let mut placement = ChaCha8Rng::seed_from_u64(self.seed);
        placement.set_stream(u64::from_le_bytes(*b"position"));
        let mut genetics = ChaCha8Rng::seed_from_u64(self.seed);
        genetics.set_stream(u64::from_le_bytes(*b"founders"));
        for _ in 0..self.config.num_organisms {
            let Some(position) = (0..FOUNDER_PLACEMENT_ATTEMPTS)
                .map(|_| sample_position(&mut placement, self.space.width))
                .find(|&p| !self.space.blocked(p, ORGANISM_RADIUS))
            else {
                continue;
            };
            let genome = if self.founder_genome_pool.is_empty() {
                generate_seed_genome(&self.config.seed_genome_config, &mut genetics)
            } else {
                let idx = genetics.random_range(0..self.founder_genome_pool.len());
                self.founder_genome_pool[idx].clone()
            };
            let facing = Self::random_facing(&mut placement);
            let organism = self.build_organism(genome, position, facing, OrganismOrigin::Founder);
            self.add_organism(organism);
        }
    }

    fn build_organism(
        &mut self,
        genome: OrganismGenome,
        position: Vec3,
        facing: Orientation,
        origin: OrganismOrigin,
    ) -> OrganismState {
        let mut organism = OrganismState::new(
            self.alloc_organism_id(),
            position,
            facing,
            origin,
            express_genome(&genome),
            genome,
        );
        refresh_organism_base_metabolic_cost(
            &mut organism,
            self.config.body_mass_metabolic_cost_coeff,
        );
        organism
    }

    fn random_facing(rng: &mut impl Rng) -> Orientation {
        let u = rng.random::<f32>();
        let (a, b) = (rng.random::<f32>() * std::f32::consts::TAU).sin_cos();
        let (c, d) = (rng.random::<f32>() * std::f32::consts::TAU).sin_cos();
        let s = (1.0 - u).sqrt();
        let t = u.sqrt();
        Orientation(Quat::from_xyzw(a * s, b * s, c * t, d * t).normalize())
    }

    fn alloc_organism_id(&mut self) -> OrganismId {
        let id = OrganismId(self.next_organism_id);
        self.next_organism_id += 1;
        id
    }
}
