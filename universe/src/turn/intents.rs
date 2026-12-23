use super::*;

type Scratch = <OrganismState as crate::parts::Organism>::Scratch;

impl Neurogenesis {
    pub(super) fn evaluate_controllers(&mut self, world: &mut World) -> Vec<Decision> {
        let mut decisions = std::mem::take(&mut self.scratch.decisions);
        let limits = self.limits();
        let settings = &self.settings;
        let tick_key = world.seed() ^ world.turn().wrapping_mul(RNG_TURN_MIX);
        let (organisms, space) = world.organisms_in_space();
        #[cfg(feature = "profiling")]
        let brain_eval_started = Instant::now();

        organisms
            .par_iter_mut()
            .with_min_len(INTENT_PARALLEL_MIN_LEN)
            .map_init(Scratch::default, |scratch, organism| {
                let key = tick_key ^ organism.id.0.wrapping_mul(RNG_ORGANISM_MIX);
                let choice = organism.decide(space, settings, scratch, key);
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
            let (organisms, space) = world.organisms_in_space();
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
            organism.energy -= fee;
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

fn plan(
    organism: &mut OrganismState,
    space: &Space,
    limits: &Limits,
    choice: &Choice,
    key: u64,
) -> Decision {
    let command = choice.command;
    let facing = organism.facing.steer(command.yaw, command.pitch);
    let fee = limits.motor_energy_cost;
    organism.energy -= fee * command.effort();
    let birth_site = Reproduction::site(organism, space, fee);
    organism.life.last_motors = command;
    let desired = facing.forward() * command.thrust;
    let to = wrap(organism.position + desired, space.width);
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
