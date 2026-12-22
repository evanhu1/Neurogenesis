mod commit;
mod intents;
mod lifecycle;
mod moves;
mod reproduction;
mod snapshot;

use crate::space::{swept_distance_squared, wrap, Kind, Space};
use crate::spawn::CORPSE_ENERGY_RETENTION;
use crate::Simulation;
#[cfg(feature = "profiling")]
use crate::{profiling, profiling::TurnPhase};
use brain::{
    action_index, apply_runtime_weight_updates, compute_pending_coactivations, evaluate_brain,
    BrainEvaluation, BrainScratch,
};
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::sync::Arc;
#[cfg(feature = "profiling")]
use std::time::Instant;
#[cfg(feature = "instrumentation")]
use types::ActionRecord;
use types::{
    ActionType, EntityId, FoodKind, FoodState, OrganismFacing, OrganismId, OrganismMove,
    OrganismState, Orientation, RemovedEntityPosition, ReproductionEvent, TickDelta, Vec3,
    ORGANISM_RADIUS,
};

const RNG_TURN_MIX: u64 = 0x9E37_79B9_7F4A_7C15;
const RNG_ORGANISM_MIX: u64 = 0xBF58_476D_1CE4_E5B9;
const RNG_PREY_MIX: u64 = 0x2545_F491_4F6C_DD1D;
const SPIKE_DAMAGE_FRACTION: f32 = 0.10;
const ATTACK_DAMAGE_FRACTION: f32 = 0.5;
const HEALTH_REGEN_FRACTION: f32 = 0.10;
const INTENT_PARALLEL_MIN_LEN: usize = 64;

#[derive(Debug, Clone, Copy)]
struct OrganismIntent {
    idx: usize,
    action: ActionType,
    facing_after_actions: Orientation,
    travel: Vec3,
    confidence: f32,
    synapse_ops: u64,
}

#[derive(Debug)]
struct Decision {
    birth_site: Option<Vec3>,
    brain: BrainEvaluation,
    #[cfg(feature = "instrumentation")]
    food_visible: [bool; types::VisionSector::COUNT],
    #[cfg(feature = "instrumentation")]
    prey_in_reach: bool,
}

#[derive(Debug, Clone, Copy)]
struct MoveResolution {
    actor_idx: usize,
    actor_id: OrganismId,
    from: Vec3,
    to: Vec3,
}

/// Reusable per-tick scratch buffers owned by `Simulation` so the commit /
/// reproduction / move phases avoid O(population) heap allocations every tick.
/// Each user takes a buffer with `std::mem::take`, clears + resizes it, and
/// returns it when done, so contents never leak across ticks.
#[derive(Debug, Default)]
pub(crate) struct TurnScratch {
    removed_food: Vec<bool>,
    dead_organisms: Vec<bool>,
    move_candidates: Vec<usize>,
    accepted_motion: Vec<Vec3>,
    move_resolutions: Vec<MoveResolution>,
    intents: Vec<OrganismIntent>,
    decisions: Vec<Decision>,
}

#[derive(Default)]
struct CommitResult {
    moves: Vec<OrganismMove>,
    facing_updates: Vec<OrganismFacing>,
    removed_positions: Vec<RemovedEntityPosition>,
    food_spawned: Vec<FoodState>,
    consumptions: u64,
    predations: u64,
    actions_applied: u64,
}

macro_rules! profile_turn_phase {
    ($phase:expr, $body:block) => {{
        #[cfg(feature = "profiling")]
        let phase_started = Instant::now();
        let value = $body;
        #[cfg(feature = "profiling")]
        profiling::record_turn_phase($phase, phase_started.elapsed());
        value
    }};
}

fn build_sim_parallel_pool(thread_count: u32) -> Arc<ThreadPool> {
    let requested_threads = thread_count.max(1) as usize;
    Arc::new(
        ThreadPoolBuilder::new()
            .num_threads(requested_threads)
            .thread_name(|idx| format!("world-sim-worker-{idx}"))
            .build()
            .expect("failed to build world-sim rayon thread pool"),
    )
}

impl Simulation {
    pub(crate) fn parallel_pool(&self) -> Arc<ThreadPool> {
        let threads = self.config.intent_parallel_threads;
        self.cached_thread_pool
            .get_or_init(|| build_sim_parallel_pool(threads))
            .clone()
    }

    pub fn tick(&mut self) -> TickDelta {
        self.clear_turn_transient_state();

        #[cfg(feature = "profiling")]
        let tick_started = Instant::now();

        let (starvations, age_deaths, lifecycle_removed_positions, lifecycle_food_spawned) =
            profile_turn_phase!(TurnPhase::Lifecycle, { self.lifecycle_phase() });

        // Sense one common world in parallel, then sample in ID order. Each
        // split claims its position before the next parent chooses an action.
        let decisions = profile_turn_phase!(TurnPhase::Intents, { self.evaluate_controllers() });
        let (intents, reproduction_events) =
            profile_turn_phase!(TurnPhase::Reproduction, { self.choose_actions(&decisions) });
        self.turn_scratch.decisions = decisions;
        let synapse_ops = intents.iter().map(|intent| intent.synapse_ops).sum::<u64>();
        let resolutions =
            profile_turn_phase!(TurnPhase::MoveResolution, { self.resolve_moves(&intents) });
        let mut commit = profile_turn_phase!(TurnPhase::Commit, {
            self.commit_phase(&intents, &resolutions)
        });
        // Old-age corpses spawned during the lifecycle phase ride the same
        // food-spawned channel as commit-phase corpses so the client sees
        // them. Zero-cost on ticks without age deaths.
        commit.food_spawned.extend(lifecycle_food_spawned);

        // Commit was the last reader of the intents and move resolutions;
        // return the buffers to TurnScratch for reuse next tick.
        self.turn_scratch.intents = intents;
        self.turn_scratch.move_resolutions = resolutions;

        let births = reproduction_events.len();
        profile_turn_phase!(TurnPhase::Age, {
            self.increment_age_for_survivors(births);
        });
        self.apply_post_commit_runtime_weight_updates();
        // Surviving parents remain in ID order, followed by this tick's babies.
        let spawned = profile_turn_phase!(TurnPhase::Spawn, {
            self.organisms[self.organisms.len() - births..].to_vec()
        });

        profile_turn_phase!(TurnPhase::ConsistencyCheck, {
            self.debug_assert_consistent_state();
        });

        let removed_positions = profile_turn_phase!(TurnPhase::MetricsAndDelta, {
            self.turn = self.turn.saturating_add(1);
            self.metrics.turns = self.turn;
            self.metrics.synapse_ops_last_turn = synapse_ops;
            self.metrics.actions_applied_last_turn = commit.actions_applied;
            self.metrics.consumptions_last_turn = commit.consumptions;
            self.metrics.predations_last_turn = commit.predations;
            self.metrics.total_consumptions += commit.consumptions;
            self.metrics.reproductions_last_turn = births as u64;
            self.metrics.starvations_last_turn = starvations;
            self.metrics.age_deaths_last_turn = age_deaths;
            self.refresh_population_metrics();

            let mut removed_positions = commit.removed_positions;
            removed_positions.extend(lifecycle_removed_positions);
            removed_positions
        });

        #[cfg(feature = "profiling")]
        profiling::record_tick_total(tick_started.elapsed());

        TickDelta {
            turn: self.turn,
            moves: commit.moves,
            facing_updates: commit.facing_updates,
            removed_positions,
            spawned,
            reproduction_events,
            food_spawned: commit.food_spawned,
            metrics: self.metrics.clone(),
        }
    }

    fn apply_post_commit_runtime_weight_updates(&mut self) {
        if !self.config.runtime_plasticity_enabled || self.config.force_random_actions {
            // Nothing on this path consumes the plasticity pass, so skipping it
            // keeps organisms byte-identical. Sensing momentum uses the
            // separate `energy_at_last_sensing` stash, untouched here.
            return;
        }

        let any_learners = self
            .organisms
            .iter()
            .any(|o| o.genome.plasticity.hebb_eta_gain > 0.0);

        #[cfg(feature = "profiling")]
        let plasticity_started = Instant::now();

        // Newborns have no current coactivation and learn from their first decision.
        let thread_pool = self.parallel_pool();
        let organisms = &mut self.organisms;
        let update = |organism: &mut OrganismState| {
            if organism.age_turns > 0 {
                apply_runtime_weight_updates(organism);
            }
        };
        if any_learners {
            thread_pool.install(|| {
                organisms
                    .par_iter_mut()
                    .with_min_len(INTENT_PARALLEL_MIN_LEN)
                    .for_each(update);
            });
        } else {
            organisms.iter_mut().for_each(update);
        }

        #[cfg(feature = "profiling")]
        profiling::record_brain_plasticity_total(plasticity_started.elapsed());
    }
}

fn organism_health_regeneration(organism: &OrganismState) -> f32 {
    (organism.max_health.max(1.0) * HEALTH_REGEN_FRACTION).max(0.0)
}

fn organism_index_by_id(organisms: &[OrganismState], id: OrganismId) -> Option<usize> {
    organisms
        .binary_search_by_key(&id, |organism| organism.id)
        .ok()
}

fn food_index_by_id(foods: &[FoodState], id: types::FoodId) -> Option<usize> {
    foods.binary_search_by_key(&id, |food| food.id).ok()
}

fn action_rng_seed(sim_seed: u64, tick: u64, organism_id: OrganismId) -> u64 {
    let mixed =
        sim_seed ^ tick.wrapping_mul(RNG_TURN_MIX) ^ organism_id.0.wrapping_mul(RNG_ORGANISM_MIX);
    mix_u64(mixed)
}

fn deterministic_action_sample(sim_seed: u64, tick: u64, organism_id: OrganismId) -> f32 {
    let sample = (action_rng_seed(sim_seed, tick, organism_id) >> 40) as u32;
    sample as f32 / ((1_u32 << 24) - 1) as f32
}

/// Predation roll in [0, 1] as a deterministic hash of
/// `(seed, turn, predator id, prey id)` — same scheme as
/// `deterministic_action_sample`, so attack outcomes are independent of
/// commit iteration order and shared RNG state.
fn deterministic_predation_sample(
    sim_seed: u64,
    tick: u64,
    predator_id: OrganismId,
    prey_id: OrganismId,
) -> f32 {
    let mixed = sim_seed
        ^ tick.wrapping_mul(RNG_TURN_MIX)
        ^ predator_id.0.wrapping_mul(RNG_ORGANISM_MIX)
        ^ prey_id.0.wrapping_mul(RNG_PREY_MIX);
    let sample = (mix_u64(mixed) >> 40) as u32;
    sample as f32 / ((1_u32 << 24) - 1) as f32
}

fn mix_u64(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^= value >> 31;
    value
}
