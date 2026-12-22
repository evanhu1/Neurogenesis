use super::*;

impl Neurogenesis {
    pub(super) fn commit_phase(&mut self, world: &mut World, decisions: &[Decision]) {
        for (idx, decision) in decisions.iter().enumerate() {
            world.turn_to(idx, decision.facing);
            let motors = &world.organisms()[idx].life.last_motors;
            world.metrics.actions_applied_last_turn += motors.count();
        }
        self.apply_moves(world, decisions);
        self.resolve_interactions(world, decisions.len());
        world.clear_removed();
        self.replenish_food_supply(world);
    }

    fn apply_moves(&mut self, world: &mut World, decisions: &[Decision]) {
        let accepted = self.scratch.accepted.iter().enumerate();
        for (idx, _) in accepted.filter(|(_, &moves)| moves) {
            world.move_to(idx, decisions[idx].to);
            #[cfg(feature = "instrumentation")]
            {
                self.action_records[idx].moved = true;
            }
        }
    }

    fn resolve_interactions(&mut self, world: &mut World, actors: usize) {
        let cos_squared = self.settings.interaction_cos_squared();
        let mut targets = std::mem::take(&mut self.scratch.targets);
        let space = world.space();
        world.organisms()[..actors]
            .par_iter()
            .with_min_len(INTENT_PARALLEL_MIN_LEN)
            .map(|o| {
                o.life
                    .last_motors
                    .mouth
                    .and_then(|_| space.nearest_ahead(o, INTERACTION_REACH, cos_squared))
            })
            .collect_into_vec(&mut targets);
        let mut corpses_added = false;
        for (idx, &target) in targets.iter().enumerate() {
            let organism = &world.organisms()[idx];
            let Some(mouth) = organism.life.last_motors.mouth else {
                continue;
            };
            if world.is_dead(idx) {
                continue;
            }
            let stale = corpses_added || target.is_some_and(|id| !world.is_present(id));
            let target = if stale {
                world
                    .space()
                    .nearest_ahead(organism, INTERACTION_REACH, cos_squared)
            } else {
                target
            };
            match (mouth, target) {
                (MouthAction::Eat, Some(EntityId::Food(id))) => self.consume_food(world, idx, id),
                (MouthAction::Attack, Some(EntityId::Organism(id))) => {
                    let prey = world.organism_index(id).expect("indexed prey");
                    if prey < actors {
                        corpses_added |= self.attack(world, idx, prey);
                    }
                }
                _ => {}
            }
        }
        self.scratch.targets = targets;
    }

    fn consume_food(&mut self, world: &mut World, eater: usize, id: FoodId) {
        let food = world.take_food(id);
        if food.kind == FoodKind::Plant {
            self.schedule_food_regrowth(world.turn(), food.position);
        }
        self.feed(world, eater, food.kind, food.energy);
    }

    fn feed(&mut self, world: &mut World, eater: usize, kind: FoodKind, energy: f32) {
        let organism = &mut world.organisms_mut()[eater];
        organism.energy += energy;
        let life = &mut organism.life;
        match kind {
            FoodKind::Plant => life.plant_consumptions_count += 1,
            FoodKind::Corpse => life.prey_consumptions_count += 1,
        }
        #[cfg(feature = "instrumentation")]
        {
            let record = &mut self.action_records[eater];
            record.meal = Some(kind);
            record.mouth_succeeded = true;
            record.consumptions_count = life.consumptions_count();
            record.plant_consumptions_count = life.plant_consumptions_count;
            record.prey_consumptions_count = life.prey_consumptions_count;
        }
        world.metrics.consumptions_last_turn += 1;
        world.metrics.total_consumptions += 1;
    }

    fn attack(&mut self, world: &mut World, predator: usize, prey: usize) -> bool {
        let organisms = world.organisms();
        let (hunter, victim) = (&organisms[predator], &organisms[prey]);
        let strength = hunter.life.max_health;
        let success = (strength / victim.life.max_health.max(1.0)).min(1.0);
        let sample =
            deterministic_predation_sample(world.seed(), world.turn(), hunter.id, victim.id);
        if sample >= success {
            return false;
        }
        #[cfg(feature = "instrumentation")]
        {
            self.action_records[predator].mouth_succeeded = true;
        }
        let victim = &mut world.organisms_mut()[prey];
        let damage = (strength * ATTACK_DAMAGE_FRACTION).min(victim.life.health);
        victim.life.health -= damage;
        victim.life.damage_taken_last_turn += damage;
        if victim.life.health > 0.0 {
            return false;
        }
        let (position, energy, color) = (victim.position, victim.energy, victim.color);
        let direct = self.settings.consume_on_kill;
        if direct {
            let retained = energy.max(0.0) * CORPSE_ENERGY_RETENTION;
            self.feed(world, predator, FoodKind::Corpse, retained);
        }
        world.kill(prey, Death::Predation);
        !direct && leave_corpse(world, position, energy, color)
    }
}
