use super::*;

struct CommitPhaseContext<'a> {
    sim: &'a mut Simulation,
    decisions: &'a [Decision],
    resolutions: &'a [MoveResolution],
    removed_food: Vec<bool>,
    dead_organisms: Vec<bool>,
    result: CommitResult,
}

impl Simulation {
    pub(super) fn commit_phase(
        &mut self,
        decisions: &[Decision],
        resolutions: &[MoveResolution],
    ) -> CommitResult {
        CommitPhaseContext::new(self, decisions, resolutions).run()
    }
}

impl<'a> CommitPhaseContext<'a> {
    fn new(
        sim: &'a mut Simulation,
        decisions: &'a [Decision],
        resolutions: &'a [MoveResolution],
    ) -> Self {
        let org_count = sim.organisms.len();
        let food_count = sim.foods.len();
        let mut removed_food = std::mem::take(&mut sim.turn_scratch.removed_food);
        removed_food.clear();
        removed_food.resize(food_count, false);
        let mut dead_organisms = std::mem::take(&mut sim.turn_scratch.dead_organisms);
        dead_organisms.clear();
        dead_organisms.resize(org_count, false);
        Self {
            sim,
            decisions,
            resolutions,
            removed_food,
            dead_organisms,
            result: CommitResult::default(),
        }
    }

    fn run(mut self) -> CommitResult {
        self.apply_facing();
        self.apply_moves();
        self.resolve_interactions();
        self.finalize();
        self.result
    }

    fn apply_facing(&mut self) {
        for (idx, intent) in self.decisions.iter().enumerate() {
            let organism = &mut self.sim.organisms[idx];
            if organism.facing != intent.facing {
                self.result.facing_updates.push(OrganismFacing {
                    id: organism.id,
                    facing: intent.facing,
                });
            }
            organism.facing = intent.facing;
            self.result.actions_applied += organism.last_motors.count();
        }
    }

    fn apply_moves(&mut self) {
        for m in self.resolutions {
            let mut body = self.sim.space.remove(m.from, Kind::Organism(m.actor_id));
            body.position = m.to;
            self.sim.space.insert(body);
            self.sim.organisms[m.actor_idx].position = m.to;
            #[cfg(feature = "instrumentation")]
            {
                self.sim.action_records[m.actor_idx].moved = true;
            }
        }
    }

    fn resolve_interactions(&mut self) {
        for idx in 0..self.decisions.len() {
            if self.dead_organisms[idx] {
                continue;
            }
            let organism = &self.sim.organisms[idx];
            let Some(mouth) = organism.last_motors.mouth else {
                continue;
            };
            match (mouth, self.sim.space.target_ahead(organism)) {
                (MouthAction::Eat, Some(Kind::Food(id))) => self.consume_food(idx, id),
                (MouthAction::Attack, Some(Kind::Organism(id))) => {
                    self.resolve_attack_damage(idx, id)
                }
                _ => {}
            }
        }
    }

    fn consume_food(&mut self, predator_idx: usize, food_id: types::FoodId) {
        let i = food_index_by_id(&self.sim.foods, food_id).expect("indexed food");
        if i >= self.removed_food.len() {
            self.removed_food.resize(self.sim.foods.len(), false);
        }
        debug_assert!(!self.removed_food[i]);
        let food = &self.sim.foods[i];
        let (position, energy, kind) = (food.position, food.energy, food.kind);
        self.removed_food[i] = true;
        self.sim.space.remove(position, Kind::Food(food_id));
        if kind == FoodKind::Plant {
            self.sim.schedule_food_regrowth(position);
        }
        self.feed(predator_idx, kind, energy);
        self.result.removed_positions.push(RemovedEntityPosition {
            entity_id: EntityId::Food(food_id),
            position,
        });
    }

    fn feed(&mut self, predator_idx: usize, kind: FoodKind, energy: f32) {
        let predator = &mut self.sim.organisms[predator_idx];
        predator.energy += energy;
        predator.consumptions_count += 1;
        match kind {
            FoodKind::Plant => predator.plant_consumptions_count += 1,
            FoodKind::Corpse => predator.prey_consumptions_count += 1,
        }
        #[cfg(feature = "instrumentation")]
        {
            let (total, plant, prey) = (
                predator.consumptions_count,
                predator.plant_consumptions_count,
                predator.prey_consumptions_count,
            );
            self.sim
                .record_consumption_counts(predator_idx, kind, total, plant, prey);
        }
        self.result.consumptions += 1;
    }

    fn resolve_attack_damage(&mut self, predator_idx: usize, prey_id: OrganismId) {
        let prey_idx = organism_index_by_id(&self.sim.organisms, prey_id).expect("indexed prey");
        if prey_idx >= self.decisions.len() {
            return;
        }
        let predator = &self.sim.organisms[predator_idx];
        let success =
            (predator.max_health / self.sim.organisms[prey_idx].max_health.max(1.0)).min(1.0);
        let sample =
            deterministic_predation_sample(self.sim.seed, self.sim.turn, predator.id, prey_id);
        if sample >= success {
            return;
        }
        let damage =
            (predator.max_health * ATTACK_DAMAGE_FRACTION).min(self.sim.organisms[prey_idx].health);
        let prey = &mut self.sim.organisms[prey_idx];
        prey.health -= damage;
        prey.damage_taken_last_turn += damage;
        let killed = prey.health <= 0.0;
        let retained = prey.energy.max(0.0) * CORPSE_ENERGY_RETENTION;
        #[cfg(feature = "instrumentation")]
        {
            self.sim.action_records[predator_idx].mouth_succeeded = true;
        }
        if killed {
            self.result.predations += 1;
            let direct = self.sim.config.consume_on_kill;
            if direct {
                self.feed(predator_idx, FoodKind::Corpse, retained);
            }
            self.kill_organism(prey_idx, !direct);
        }
    }

    fn kill_organism(&mut self, idx: usize, leave_corpse: bool) {
        debug_assert!(!self.dead_organisms[idx]);
        self.dead_organisms[idx] = true;
        let o = &self.sim.organisms[idx];
        let position = o.position;
        self.result.removed_positions.push(RemovedEntityPosition {
            entity_id: EntityId::Organism(o.id),
            position,
        });
        self.sim.space.remove(position, Kind::Organism(o.id));
        if leave_corpse {
            if let Some(corpse) =
                self.sim
                    .spawn_corpse(position, o.energy, o.genome.lifecycle.body_color)
            {
                self.result.food_spawned.push(corpse);
            }
        }
    }

    fn finalize(&mut self) {
        self.sim.compact_organism_state(&self.dead_organisms);

        if self.removed_food.iter().any(|&removed| removed) {
            let food_count = self.removed_food.len();
            let mut write = 0_usize;
            for read in 0..self.sim.foods.len() {
                if read >= food_count || !self.removed_food[read] {
                    if write != read {
                        self.sim.foods.swap(write, read);
                    }
                    write += 1;
                }
            }
            self.sim.foods.truncate(write);
        }

        self.result
            .food_spawned
            .extend(self.sim.replenish_food_supply());
        self.result.moves = self
            .resolutions
            .iter()
            .map(|resolution| OrganismMove {
                id: resolution.actor_id,
                from: resolution.from,
                to: resolution.to,
            })
            .collect();

        self.sim.turn_scratch.removed_food = std::mem::take(&mut self.removed_food);
        self.sim.turn_scratch.dead_organisms = std::mem::take(&mut self.dead_organisms);
    }
}
