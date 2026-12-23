use super::lifecycle::leave_corpse;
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
        self.environment.renew(&self.settings.environment, world);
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
        let limits = self.limits();
        let (reach, cos_squared) = (limits.reach, limits.cos_squared());
        let mut targets = std::mem::take(&mut self.scratch.targets);
        let space = world.space();
        world.organisms()[..actors]
            .par_iter()
            .with_min_len(INTENT_PARALLEL_MIN_LEN)
            .map(|o| {
                o.life
                    .last_motors
                    .mouth
                    .and_then(|_| space.nearest_ahead(o, reach, cos_squared))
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
                world.space().nearest_ahead(organism, reach, cos_squared)
            } else {
                target
            };
            match (mouth, target) {
                (MouthAction::Eat, Some(EntityId::Item(id))) => self.consume_food(world, idx, id),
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

    fn consume_food(&mut self, world: &mut World, eater: usize, id: ItemId) {
        let food = world.take(id);
        let settings = &self.settings.environment;
        self.environment.eaten(settings, world.turn(), &food);
        self.feed(world, eater, food.kind, food.energy);
    }

    fn feed(&mut self, world: &mut World, eater: usize, kind: FoodKind, energy: f32) {
        let organism = &mut world.organisms_mut()[eater];
        organism.eat(kind, energy);
        #[cfg(feature = "instrumentation")]
        self.action_records[eater].ate(kind, &organism.life);
        world.metrics.consumptions_last_turn += 1;
        world.metrics.total_consumptions += 1;
    }

    fn attack(&mut self, world: &mut World, predator: usize, prey: usize) -> bool {
        let organisms = world.organisms();
        let (hunter, victim) = (&organisms[predator], &organisms[prey]);
        let strength = hunter.life.max_health;
        let luck = deterministic_predation_sample(world.seed(), world.turn(), hunter.id, victim.id);
        let victim = &mut world.organisms_mut()[prey];
        let hit = victim.hit(strength, luck);
        let (position, energy, color) = (victim.position, victim.energy, victim.color);
        #[cfg(feature = "instrumentation")]
        if hit != Hit::Missed {
            self.action_records[predator].mouth_succeeded = true;
        }
        if hit != Hit::Killed {
            return false;
        }
        let direct = self.settings.organism.consume_on_kill;
        if direct {
            let retained = Environment::remains(energy.max(0.0));
            self.feed(world, predator, FoodKind::Corpse, retained);
        }
        world.kill(prey);
        world.metrics.predations_last_turn += 1;
        !direct && leave_corpse(world, position, energy, color)
    }
}
