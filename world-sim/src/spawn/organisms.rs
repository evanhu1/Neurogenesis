use super::*;
use crate::metabolism::refresh_organism_base_metabolic_cost;

/// Limit rejection sampling when the initial habitat is densely occupied.
const FOUNDER_PLACEMENT_ATTEMPTS: usize = 64;

impl Simulation {
    /// Insert the child immediately, leaving later parents to choose from
    /// the remaining space. Rejected placements consume no IDs or randomness.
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
        let params = OrganismSpawnParams {
            species_id: Some(parent.species_id),
            position,
            generation: parent.generation.saturating_add(1),
            facing: parent.facing.opposite(),
            starting_energy_override: Some(energy),
        };
        mutate_genome(
            &mut genome,
            &self.config.seed_genome_config,
            self.config.global_mutation_rate_modifier,
            self.config.meta_mutation_enabled,
            &mut self.rng,
        );
        let child = self.build_organism(genome, params);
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
            let organism = self.build_organism(
                genome,
                OrganismSpawnParams {
                    species_id: None,
                    position,
                    generation: 0,
                    facing,
                    starting_energy_override: None,
                },
            );
            self.add_organism(organism);
        }
    }

    fn build_organism(
        &mut self,
        mut genome: OrganismGenome,
        params: OrganismSpawnParams,
    ) -> OrganismState {
        genome.topology.vision_distance = genome
            .topology
            .vision_distance
            .clamp(MIN_MUTATED_VISION_DISTANCE, MAX_MUTATED_VISION_DISTANCE);
        genome.lifecycle.body_color = genome.lifecycle.body_color.clamped();
        let id = self.alloc_organism_id();
        // Founders (no inherited species) take their own ID as species ID.
        let species_id = params.species_id.unwrap_or(SpeciesId(id.0));
        let max_health = genome.lifecycle.body_mass as f32;
        let starting_energy = params.starting_energy_override.unwrap_or(max_health);
        let mut organism = OrganismState {
            id,
            species_id,
            position: params.position,
            generation: params.generation,
            age_turns: 0,
            facing: params.facing,
            energy: starting_energy,
            health: max_health,
            max_health,
            energy_at_last_sensing: starting_energy,
            damage_taken_last_turn: 0.0,
            consumptions_count: 0,
            plant_consumptions_count: 0,
            prey_consumptions_count: 0,
            reproductions_count: 0,
            last_action_taken: ActionType::Idle,
            base_metabolic_cost: 0.0,
            #[cfg(feature = "instrumentation")]
            instrumentation: Default::default(),
            brain: express_genome(&genome),
            genome,
        };
        refresh_organism_base_metabolic_cost(
            &mut organism,
            self.config.body_mass_metabolic_cost_coeff,
        );
        organism
    }

    fn random_facing(&mut self) -> Orientation {
        // Uniform rotation on SO(3), including roll, without polar bias.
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
