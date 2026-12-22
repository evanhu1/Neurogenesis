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
        let cost = self.config.move_action_energy_cost;
        let random = self.config.force_random_actions;
        let plasticity = self.config.runtime_plasticity_enabled;
        #[cfg(feature = "profiling")]
        let brain_eval_started = Instant::now();

        thread_pool.install(|| {
            self.organisms
                .par_iter_mut()
                .with_min_len(INTENT_PARALLEL_MIN_LEN)
                .map_init(Scratch::default, |scratch, organism| {
                    let birth_site = reproduction::birth_site(organism, space, cost);
                    #[cfg_attr(not(feature = "instrumentation"), allow(unused_variables))]
                    let food_visible = encode_sensory_inputs(
                        organism,
                        space,
                        &mut scratch.vision,
                        birth_site.is_some(),
                    );
                    let brain = if random {
                        BrainEvaluation::default()
                    } else {
                        let result = evaluate_brain(organism, &mut scratch.brain);
                        if plasticity {
                            compute_pending_coactivations(organism, &mut scratch.brain);
                        }
                        result
                    };
                    Decision {
                        birth_site,
                        brain,
                        #[cfg(feature = "instrumentation")]
                        food_visible,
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

    pub(super) fn choose_actions(
        &mut self,
        decisions: &[Decision],
    ) -> (Vec<OrganismIntent>, Vec<ReproductionEvent>) {
        let mut intents = std::mem::take(&mut self.turn_scratch.intents);
        intents.clear();
        intents.reserve(decisions.len());
        #[cfg(feature = "instrumentation")]
        self.action_records.clear();
        let mut births = Vec::new();
        let cost = self.config.move_action_energy_cost;
        for (idx, decision) in decisions.iter().enumerate() {
            let organism = &mut self.organisms[idx];
            // The only change since sensing can be an earlier birth. If it
            // claimed this site, look for another before sampling.
            let site = match decision.birth_site {
                Some(p) if !births.is_empty() && self.space.blocked(p, ORGANISM_RADIUS) => {
                    reproduction::birth_site(organism, &self.space, cost)
                }
                original => original,
            };
            let action = brain::sample_action_from_logits(
                (!self.config.force_random_actions).then_some(decision.brain.action_logits),
                self.config.action_temperature,
                site.is_some(),
                deterministic_action_sample(self.seed, self.turn, organism.id),
            );
            organism.last_action_taken = action;
            let logit = if action == ActionType::Idle {
                organism.health = (organism.health + organism_health_regeneration(organism))
                    .min(organism.max_health);
                0.0
            } else {
                organism.energy -= cost;
                decision.brain.action_logits[action_index(action)]
            };
            intents.push(intent_from_selected_action(
                idx,
                organism,
                action,
                logit,
                decision.brain.synapse_ops,
            ));
            #[cfg(feature = "instrumentation")]
            self.action_records
                .push(instrument_action_record(organism, decision, site.is_some()));
            if action == ActionType::Reproduce {
                births.push(self.split(
                    idx,
                    site.expect("only a funded, clear site enables reproduction"),
                ));
            }
        }
        (intents, births)
    }
}

fn intent_from_selected_action(
    idx: usize,
    organism: &OrganismState,
    selected_action: ActionType,
    selected_action_logit: f32,
    synapse_ops: u64,
) -> OrganismIntent {
    // Keep the one-command neural policy. Its analog logit sets the stride
    // or angular excursion without snapping the resulting pose to a lattice.
    let strength = (0.75 + selected_action_logit * 0.25).clamp(0.5, 1.0);
    let angle = strength * std::f32::consts::FRAC_PI_4;
    let facing = organism.facing;
    let facing_after_actions = match selected_action {
        ActionType::TurnLeft => facing.yaw(-angle),
        ActionType::TurnRight => facing.yaw(angle),
        ActionType::PitchUp => facing.pitch(angle),
        ActionType::PitchDown => facing.pitch(-angle),
        _ => facing,
    };
    OrganismIntent {
        idx,
        action: selected_action,
        facing_after_actions,
        travel: if selected_action == ActionType::Forward {
            facing.forward() * strength
        } else {
            Vec3::ZERO
        },
        confidence: selected_action_logit,
        synapse_ops,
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
        selected_action: organism.last_action_taken,
        reproduction_available,
        prey_in_reach: decision.prey_in_reach,
        meal: None,
        action_failed: organism.last_action_taken.can_fail(),
        food_visible: decision.food_visible,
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
