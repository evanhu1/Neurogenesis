use super::*;

type Scratch = <OrganismState as crate::parts::Organism>::Scratch;

impl Neurogenesis {
    pub(super) fn evaluate_controllers(&mut self, world: &mut World) -> Vec<Decision> {
        let mut decisions = std::mem::take(&mut self.scratch.decisions);
        let limits = self.limits();
        let settings = &self.settings;
        let TurnScratch {
            bodies,
            near_bodies,
            near_foods,
            ..
        } = &mut self.scratch;
        bodies.clear();
        bodies.extend(world.organisms().iter().map(|o| o.presence()));
        let (body, food) = (Presence::traits, scents);
        near_bodies.chart(world.width(), bodies, |body| body.position, body);
        near_foods.chart(world.width(), world.items(), |food| food.position, food);
        let turn = world.turn();
        let tick_key = world.seed() ^ turn.wrapping_mul(RNG_TURN_MIX);
        let (organisms, foods, space) = world.organisms_in_space();
        let around = Surroundings {
            sunlight: Environment::sunlight(&settings.environment, turn),
            space,
            bodies,
            foods,
            near_bodies,
            near_foods,
        };
        #[cfg(feature = "profiling")]
        let brain_eval_started = Instant::now();

        organisms
            .par_iter_mut()
            .with_min_len(INTENT_PARALLEL_MIN_LEN)
            .map_init(Scratch::default, |scratch, organism| {
                let key = tick_key ^ organism.id.0.wrapping_mul(RNG_ORGANISM_MIX);
                let choice = organism.decide(&around, settings, scratch, key);
                organism.life.damage_taken_last_turn = 0.0;
                plan(organism, space, &limits, &choice, key)
            })
            .collect_into_vec(&mut decisions);

        #[cfg(feature = "profiling")]
        profiling::record_brain_eval_total(brain_eval_started.elapsed());
        decisions
    }

    pub(super) fn resolve_births(&mut self, world: &mut World, decisions: &[Decision]) {
        #[cfg(feature = "instrumentation")]
        {
            self.action_records.clear();
            self.action_records
                .extend(decisions.iter().map(|decision| decision.record.clone()));
        }
        let fee = self.limits().motor_energy_cost;
        for (idx, decision) in decisions.iter().enumerate() {
            let Some(position) = decision.birth_site else {
                continue;
            };
            if !decision.splits && cfg!(not(feature = "instrumentation")) {
                continue;
            }
            let (organisms, _, space) = world.organisms_in_space();
            let organism = &mut organisms[idx];
            let crowded = space.blocked(position, ORGANISM_RADIUS);
            let site = if crowded {
                Reproduction::site(organism, space, fee)
            } else {
                Some(position)
            };
            #[cfg(feature = "instrumentation")]
            {
                self.action_records[idx].reproduction_available = site.is_some();
            }
            if !decision.splits {
                continue;
            }
            let Some(position) = site else {
                organism.rest();
                continue;
            };
            organism.life.last_motors.reproduce = true;
            organism.energy -= fee + organism.genome.body().body_mass as f32;
            #[cfg(feature = "instrumentation")]
            {
                self.action_records[idx].motors = organism.life.last_motors;
            }
            let investment = Reproduction::investment(organism.energy);
            self.spawn_offspring(world, idx, position, investment)
                .expect("birth site was just checked");
            world.metrics.reproductions_last_turn += 1;
        }
    }
}

fn scents(food: &Food) -> [f32; FoodKind::COUNT] {
    match food.kind {
        FoodKind::Plant => [food.energy, 0.0],
        FoodKind::Corpse => [0.0, food.energy],
    }
}

fn rebound(facing: Orientation) -> Orientation {
    let ahead = facing.forward();
    let turned = Quat::from_rotation_arc(ahead, ahead * Vec3::new(1.0, -1.0, 1.0));
    Orientation((turned * facing.0).normalize())
}

fn plan(
    organism: &mut OrganismState,
    space: &Space,
    limits: &Limits,
    choice: &Choice,
    key: u64,
) -> Decision {
    let command = choice.command;
    let length = organism.genome.body().length();
    let facing = organism
        .facing
        .steer(command.yaw / length, command.pitch / length);
    let fee = limits.motor_energy_cost;
    organism.energy -= fee * length * length * command.effort();
    let birth_site = Reproduction::site(organism, space, fee);
    organism.life.last_motors = command;
    let desired = facing.forward() * organism.swim(command.thrust);
    let ahead = organism.position + desired;
    let to = Environment::confine(ahead, space.width);
    let facing = if to.y == ahead.y {
        facing
    } else {
        rebound(facing)
    };
    let travel = (command.thrust > 0.0 && to != organism.position)
        .then(|| moves::travel(organism.position, to, desired, space.width));
    let urge = organism.life.drives[ActionType::Reproduce.index()];
    let splits = birth_site.is_some() && motor_sample(key, 2) < urge;
    if !splits {
        organism.rest();
    }
    #[cfg(feature = "instrumentation")]
    let record = ActionRecord::new(organism, space, limits, choice);
    Decision {
        birth_site,
        splits,
        facing,
        thrust: command.thrust,
        to,
        travel,
        #[cfg(feature = "instrumentation")]
        record,
    }
}
