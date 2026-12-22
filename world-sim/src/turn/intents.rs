use super::*;
use crate::sensing::{encode_sensory_inputs, VisionScratch};

#[derive(Default)]
struct Scratch {
    brain: BrainScratch,
    vision: VisionScratch,
}

#[cfg(feature = "instrumentation")]
const INTER_EMA_ALPHA: f32 = 0.05;
#[cfg(feature = "instrumentation")]
const UTILIZATION_THRESHOLD: f32 = 0.03;

impl Simulation {
    pub(super) fn evaluate_controllers(&mut self) -> Vec<Decision> {
        let thread_pool = self.parallel_pool();
        let mut decisions = std::mem::take(&mut self.turn_scratch.decisions);
        let space = &self.space;
        let cost = self.config.motor_energy_cost;
        let random = self.config.force_random_actions;
        let learning = self
            .config
            .runtime_plasticity_enabled
            .then_some(&self.config.learning);
        let tick_key = self.seed ^ self.turn.wrapping_mul(RNG_TURN_MIX);
        #[cfg(feature = "profiling")]
        let brain_eval_started = Instant::now();

        thread_pool.install(|| {
            self.organisms
                .par_iter_mut()
                .with_min_len(INTENT_PARALLEL_MIN_LEN)
                .map_init(Scratch::default, |scratch, organism| {
                    let birth_site = reproduction::birth_site(organism, space, cost);
                    #[cfg_attr(not(feature = "instrumentation"), allow(unused_variables))]
                    let food_in_range = encode_sensory_inputs(
                        organism,
                        space,
                        &mut scratch.vision,
                        birth_site.is_some(),
                    );
                    let key = tick_key ^ organism.id.0.wrapping_mul(RNG_ORGANISM_MIX);
                    let synapse_ops = if random {
                        let inputs = std::array::from_fn(|i| {
                            let u = motor_sample(key, 3 + i as u64);
                            match ActionType::ALL[i] {
                                ActionType::Thrust | ActionType::Reproduce => u,
                                _ => 2.0 * u - 1.0,
                            }
                        });
                        set_motor_activations(&mut organism.brain, inputs);
                        0
                    } else {
                        let ops = evaluate_brain(organism, &mut scratch.brain);
                        if let Some(config) = learning {
                            compute_pending_coactivations(organism, &mut scratch.brain, config);
                        }
                        ops
                    };
                    let output =
                        |motor: ActionType| organism.brain.action[motor.index()].activation;
                    let mouth = output(ActionType::Mouth);
                    let command = MotorCommand {
                        thrust: output(ActionType::Thrust),
                        yaw: output(ActionType::Yaw),
                        pitch: output(ActionType::Pitch),
                        mouth: (motor_sample(key, 1) < mouth.abs()).then_some(if mouth > 0.0 {
                            MouthAction::Eat
                        } else {
                            MouthAction::Attack
                        }),
                        reproduce: false,
                    };
                    let facing = organism.facing.steer(command.yaw, command.pitch);
                    let effort = command.effort();
                    organism.energy -= cost * effort;
                    let birth_site = birth_site.filter(|_| {
                        organism.energy - cost >= organism.genome.lifecycle.body_mass as f32
                    });
                    organism.last_motors = command;
                    Decision {
                        birth_site,
                        facing,
                        travel: facing.forward() * command.thrust,
                        synapse_ops,
                        #[cfg(feature = "instrumentation")]
                        food_in_range,
                        #[cfg(feature = "instrumentation")]
                        prey_in_reach: matches!(
                            space.target_ahead(organism),
                            Some(Kind::Organism(_))
                        ),
                    }
                })
                .collect_into_vec(&mut decisions)
        });

        #[cfg(feature = "profiling")]
        profiling::record_brain_eval_total(brain_eval_started.elapsed());
        decisions
    }

    pub(super) fn resolve_births(&mut self, decisions: &[Decision]) -> Vec<ReproductionEvent> {
        #[cfg(feature = "instrumentation")]
        self.action_records.clear();
        let mut births = Vec::new();
        let cost = self.config.motor_energy_cost;
        let tick_key = self.seed ^ self.turn.wrapping_mul(RNG_TURN_MIX);
        for (idx, decision) in decisions.iter().enumerate() {
            let organism = &mut self.organisms[idx];
            let site = match decision.birth_site {
                Some(p) if !births.is_empty() && self.space.blocked(p, ORGANISM_RADIUS) => {
                    reproduction::birth_site(organism, &self.space, cost)
                }
                original => original,
            };
            let split = site.filter(|_| {
                let key = tick_key ^ organism.id.0.wrapping_mul(RNG_ORGANISM_MIX);
                motor_sample(key, 2)
                    < organism.brain.action[ActionType::Reproduce.index()].activation
            });
            if split.is_some() {
                organism.last_motors.reproduce = true;
                organism.energy -= cost;
            } else if organism.health < organism.max_health {
                let rest = (1.0 - organism.last_motors.effort()).max(0.0);
                organism.health = (organism.health + rest * organism_health_regeneration(organism))
                    .min(organism.max_health);
            }
            #[cfg(feature = "instrumentation")]
            self.action_records
                .push(instrument_action_record(organism, decision, site.is_some()));
            if let Some(position) = split {
                births.push(self.split(idx, position));
            }
        }
        births
    }
}

#[cfg(feature = "instrumentation")]
fn instrument_action_record(
    organism: &mut OrganismState,
    decision: &Decision,
    reproduction_available: bool,
) -> ActionRecord {
    ActionRecord {
        organism_id: organism.id,
        motors: organism.last_motors,
        moved: false,
        mouth_succeeded: false,
        reproduction_available,
        prey_in_reach: decision.prey_in_reach,
        meal: None,
        food_in_range: decision.food_in_range,
        age_turns: organism.age_turns,
        utilization: update_instrumentation_utilization(organism),
        consumptions_count: organism.consumptions_count,
        plant_consumptions_count: organism.plant_consumptions_count,
        prey_consumptions_count: organism.prey_consumptions_count,
    }
}

#[cfg(feature = "instrumentation")]
fn update_instrumentation_utilization(organism: &mut OrganismState) -> f32 {
    let activations = organism
        .brain
        .inter
        .iter()
        .map(|inter| inter.neuron.activation.abs());
    let ema = &mut organism.instrumentation.inter_ema;
    let mut inter_count = 0_usize;

    if ema.len() != organism.brain.inter.len() {
        ema.clear();
        ema.extend(activations);
        inter_count = ema.len();
    } else {
        for (ema_value, activation) in ema.iter_mut().zip(activations) {
            *ema_value = (1.0 - INTER_EMA_ALPHA) * *ema_value + INTER_EMA_ALPHA * activation;
            inter_count += 1;
        }
    }

    if inter_count == 0 {
        return 0.0;
    }
    let utilized = ema
        .iter()
        .filter(|value| **value > UTILIZATION_THRESHOLD)
        .count();
    utilized as f32 / inter_count as f32
}
