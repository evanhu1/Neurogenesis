use super::*;
use crate::metabolism::refresh_organism_base_metabolic_cost;

const FOUNDER_PLACEMENT_ATTEMPTS: usize = 64;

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
        mutate_genome(
            &mut genome,
            &self.config.seed_genome_config,
            self.config.global_mutation_rate_modifier,
            self.config.meta_mutation_enabled,
            &mut self.rng,
        );
        let child = self.build_organism(genome, position, facing, origin);
        let id = child.id;
        self.add_organism(child);
        Some(id)
    }

    pub(crate) fn spawn_initial_population(&mut self) {
        for _ in 0..self.config.num_organisms {
            let Some(position) = (0..FOUNDER_PLACEMENT_ATTEMPTS)
                .map(|_| sample_position(&mut self.rng, self.space.width))
                .find(|&p| !self.space.blocked(p, ORGANISM_RADIUS))
            else {
                continue;
            };
            let genome = if self.founder_genome_pool.is_empty() {
                generate_seed_genome(&self.config.seed_genome_config, &mut self.rng)
            } else {
                let idx = self.rng.random_range(0..self.founder_genome_pool.len());
                self.founder_genome_pool[idx].clone()
            };
            let facing = self.random_facing();
            let organism = self.build_organism(genome, position, facing, OrganismOrigin::Founder);
            self.add_organism(organism);
        }
    }

    fn build_organism(
        &mut self,
        mut genome: OrganismGenome,
        position: Vec3,
        facing: Orientation,
        origin: OrganismOrigin,
    ) -> OrganismState {
        genome.topology.vision_distance = genome
            .topology
            .vision_distance
            .clamp(MIN_VISION_DISTANCE, MAX_VISION_DISTANCE);
        genome.lifecycle.body_color = genome.lifecycle.body_color.clamped();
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

    fn random_facing(&mut self) -> Orientation {
        let u = self.rng.random::<f32>();
        let (a, b) = (self.rng.random::<f32>() * std::f32::consts::TAU).sin_cos();
        let (c, d) = (self.rng.random::<f32>() * std::f32::consts::TAU).sin_cos();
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
