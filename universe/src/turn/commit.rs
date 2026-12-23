use super::lifecycle::leave_corpse;
use super::*;
use crate::organism::grip;

const CLEAN_BITE: f32 = 0.9;
const SWARM: f32 = 3.0;
const CONFUSION: f32 = 0.4;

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
        let mut targets = std::mem::take(&mut self.scratch.targets);
        let space = world.space();
        world.organisms()[..actors]
            .par_iter()
            .with_min_len(INTENT_PARALLEL_MIN_LEN)
            .map(|o| {
                o.life
                    .last_motors
                    .mouth
                    .and_then(|_| limits.touched(o, space))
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
                limits.touched(organism, world.space())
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
        let mouthful = world.organisms()[eater].mouthful();
        if mouthful <= 0.0 {
            return;
        }
        let food = &world.items()[world.item_index(id).expect("indexed food")];
        let (kind, scent, mouthful) = (food.kind, food.color, mouthful.min(food.energy));
        if mouthful < food.energy {
            world.nibble(id, mouthful);
        } else {
            let food = world.take(id);
            let settings = &self.settings.environment;
            self.environment.eaten(settings, world.turn(), &food);
        }
        let organism = &mut world.organisms_mut()[eater];
        organism.eat(kind, scent, mouthful);
        #[cfg(feature = "instrumentation")]
        self.action_records[eater].ate(kind, &organism.life);
        world.metrics.consumptions_last_turn += 1;
        world.metrics.total_consumptions += 1;
    }

    fn attack(&mut self, world: &mut World, predator: usize, prey: usize) -> bool {
        let organisms = world.organisms();
        let (hunter, victim) = (&organisms[predator], &organisms[prey]);
        let luck = deterministic_predation_sample(world.seed(), world.turn(), hunter.id, victim.id);
        let grip = grip(victim.life.health / hunter.life.max_health);
        let lunge = hunter.lunge();
        let aim = 1.0 / (1.0 + CONFUSION * lookalikes(world, hunter, victim) as f32);
        if luck >= aim * grip * lunge / (lunge + victim.dodge()) {
            return false;
        }
        let bite = hunter.bite();
        let victim = &mut world.organisms_mut()[prey];
        let torn = victim.hit(bite);
        let killed = victim.life.health <= 0.0;
        let flesh = if killed { torn + victim.flesh() } else { torn };
        let (position, color) = (victim.position, victim.color);
        let hunter = &mut world.organisms_mut()[predator];
        let meal = (CLEAN_BITE * flesh).min(hunter.room());
        hunter.eat(FoodKind::Corpse, color, meal);
        #[cfg(feature = "instrumentation")]
        self.action_records[predator].ate(FoodKind::Corpse, &hunter.life);
        if !killed {
            return false;
        }
        world.kill(prey);
        world.metrics.predations_last_turn += 1;
        leave_corpse(world, position, flesh - meal, color)
    }
}

fn lookalikes(world: &World, hunter: &OrganismState, victim: &OrganismState) -> usize {
    let mut found = 0;
    let space = world.space();
    space.any_near(victim.position, SWARM, |body, _, _| {
        if let EntityId::Organism(id) = body.kind {
            let index = world.organism_index(id).expect("indexed body");
            let other = &world.organisms()[index];
            let alike = Reproduction::compatible(&victim.genome, &other.genome);
            found += usize::from(alike && id != victim.id && id != hunter.id);
        }
        false
    });
    found
}
