use super::*;

const TURN_DRAG: f32 = 0.5;

type Scratch = <OrganismState as crate::parts::Organism>::Scratch;

impl Neurogenesis {
    pub(super) fn evaluate_controllers(&mut self, world: &mut World) -> Vec<Decision> {
        let mut decisions = std::mem::take(&mut self.scratch.decisions);
        let limits = self.limits();
        let settings = &self.settings;
        let TurnScratch { bodies, nerves, .. } = &mut self.scratch;
        bodies.clear();
        bodies.extend(world.organisms().iter().map(|o| o.presence()));
        let traces = nerves.trace(world.width(), bodies, world.items(), &limits);
        let turn = world.turn();
        let tick_key = world.seed() ^ turn.wrapping_mul(RNG_TURN_MIX);
        let (organisms, foods, space) = world.organisms_in_space();
        let around = Surroundings {
            sunlight: Environment::sunlight(&settings.environment, turn),
            blooms: self.environment.blooms(),
            vents: self.environment.vents(),
            width: space.width,
            bodies,
            foods,
        };
        #[cfg(feature = "profiling")]
        let brain_eval_started = Instant::now();

        organisms
            .par_iter_mut()
            .zip(traces)
            .with_min_len(INTENT_PARALLEL_MIN_LEN)
            .map_init(Scratch::default, |scratch, (organism, traces)| {
                let key = tick_key ^ organism.id.0.wrapping_mul(RNG_ORGANISM_MIX);
                let choice = organism.decide(&around, traces, settings, scratch, key);
                organism.life.damage_taken_last_turn = 0.0;
                plan(organism, space, traces, &limits, &choice, key)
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
            let (parent, space) = (&world.organisms()[idx], world.space());
            let site = if space.blocked(position, ORGANISM_RADIUS) || !Reproduction::ripe(parent) {
                Reproduction::site(parent, space)
            } else {
                Some(position)
            };
            let pair = site.and_then(|site| match Reproduction::mate(parent, world) {
                Some(mate) => Some((site, Some(mate))),
                None => Reproduction::buds(parent).then_some((site, None)),
            });
            #[cfg(feature = "instrumentation")]
            {
                self.action_records[idx].reproduction_available = pair.is_some();
            }
            if !decision.splits {
                continue;
            }
            let (organisms, ..) = world.organisms_in_space();
            let Some((position, mate)) = pair else {
                organisms[idx].rest();
                continue;
            };
            let share = if mate.is_some() { 0.5 } else { 1.0 };
            let cost = share * (fee + organisms[idx].genome.body().body_mass as f32);
            let mut dowry = 0.0;
            for one in std::iter::once(idx).chain(mate) {
                let organism = &mut organisms[one];
                organism.life.last_motors.reproduce = true;
                organism.energy -= cost;
                let gift = 2.0 * share * Reproduction::investment(organism.energy);
                organism.energy -= gift;
                dowry += gift;
                #[cfg(feature = "instrumentation")]
                {
                    self.action_records[one].motors = organism.life.last_motors;
                }
            }
            organisms[idx].energy += dowry;
            self.spawn_offspring(world, idx, mate, position, dowry)
                .expect("birth site was just checked");
            world.metrics.reproductions_last_turn += 1;
        }
    }
}

fn rebound(facing: Orientation) -> Orientation {
    let ahead = facing.forward();
    let turned = Quat::from_rotation_arc(ahead, ahead * Vec3::new(1.0, -1.0, 1.0));
    Orientation((turned * facing.0).normalize())
}

fn slide(organism: &OrganismState, space: &Space, travel: Vec3) -> Vec3 {
    let range = moves::sweep(travel, space.width);
    let mut nearest = (f32::INFINITY, Vec3::ZERO);
    space.any_near(organism.position, range, |body, offset, d2| {
        let clearance = (body.radius + ORGANISM_RADIUS).powi(2);
        if d2 < nearest.0
            && body.kind != EntityId::Organism(organism.id)
            && swept_distance_squared(offset, travel, space.width) < clearance
        {
            nearest = (d2, offset);
        }
        false
    });
    if nearest.0.is_finite() {
        travel.reject_from(nearest.1)
    } else {
        travel
    }
}

fn plan(
    organism: &mut OrganismState,
    space: &Space,
    traces: &Traces,
    limits: &Limits,
    choice: &Choice,
    key: u64,
) -> Decision {
    let command = choice.command;
    let length = organism.life.length;
    let facing = organism
        .facing
        .steer(command.yaw / length, command.pitch / length);
    let fee = limits.motor_energy_cost;
    organism.energy -= fee * length * length * command.effort();
    let birth_site = Reproduction::site(organism, space);
    organism.life.last_motors = command;
    let glide = 1.0 - TURN_DRAG * command.yaw.hypot(command.pitch).min(1.0);
    let mut desired = facing.forward() * organism.swim(command.thrust) * glide;
    if command.thrust > 0.0 && !traces.alone_within(moves::sweep(desired, space.width)) {
        desired = slide(organism, space, desired);
    }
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
