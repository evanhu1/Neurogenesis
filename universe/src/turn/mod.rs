mod commit;
mod intents;
mod lifecycle;
mod moves;
mod reproduction;

use crate::brain::{
    apply_runtime_weight_updates, compute_pending_coactivations, evaluate_brain,
    set_motor_activations, BrainScratch,
};
use crate::spawn::{leave_corpse, CORPSE_ENERGY_RETENTION};
#[cfg(feature = "instrumentation")]
use crate::ActionRecord;
#[cfg(feature = "profiling")]
use crate::{profiling, profiling::TurnPhase};
use crate::{
    ActionType, Life, MotorCommand, MouthAction, Neurogenesis, OrganismState, World,
    INTERACTION_REACH,
};
use kernel::{
    swept_distance_squared, wrap, Death, EntityId, FoodId, FoodKind, OrganismId, Orientation,
    Space, Vec3, ORGANISM_RADIUS,
};
use rayon::prelude::*;
#[cfg(feature = "profiling")]
use std::time::Instant;

const RNG_TURN_MIX: u64 = 0x9E37_79B9_7F4A_7C15;
const RNG_ORGANISM_MIX: u64 = 0xBF58_476D_1CE4_E5B9;
const RNG_PREY_MIX: u64 = 0x2545_F491_4F6C_DD1D;
const ATTACK_DAMAGE_FRACTION: f32 = 0.5;
const HEALTH_REGEN_FRACTION: f32 = 0.10;
const INTENT_PARALLEL_MIN_LEN: usize = 16;

#[derive(Debug)]
struct Decision {
    birth_site: Option<Vec3>,
    splits: bool,
    facing: Orientation,
    thrust: f32,
    to: Vec3,
    travel: Option<Vec3>,
    synapse_ops: u64,
    #[cfg(feature = "instrumentation")]
    record: ActionRecord,
}

#[derive(Debug, Default)]
struct Course {
    clear: bool,
    rivals: Vec<usize>,
}

#[derive(Debug, Default)]
pub(crate) struct TurnScratch {
    ids: Vec<OrganismId>,
    courses: Vec<Course>,
    move_candidates: Vec<(f32, usize)>,
    accepted: Vec<bool>,
    targets: Vec<Option<EntityId>>,
    decisions: Vec<Decision>,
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

impl Neurogenesis {
    pub(crate) fn run_turn(&mut self, world: &mut World) {
        #[cfg(feature = "profiling")]
        let turn_started = Instant::now();

        for organism in world.organisms_mut() {
            organism.life.damage_taken_last_turn = 0.0;
        }
        profile_turn_phase!(TurnPhase::Lifecycle, { self.lifecycle_phase(world) });
        let decisions =
            profile_turn_phase!(TurnPhase::Intents, { self.evaluate_controllers(world) });
        world.metrics.synapse_ops_last_turn = decisions.iter().map(|d| d.synapse_ops).sum();
        profile_turn_phase!(TurnPhase::Reproduction, {
            self.resolve_births(world, &decisions)
        });
        profile_turn_phase!(TurnPhase::MoveResolution, {
            self.resolve_moves(world, &decisions)
        });
        profile_turn_phase!(TurnPhase::Commit, { self.commit_phase(world, &decisions) });
        self.scratch.decisions = decisions;

        #[cfg(feature = "profiling")]
        profiling::record_tick_total(turn_started.elapsed());
    }
}

fn health_regeneration(life: &Life) -> f32 {
    (life.max_health.max(1.0) * HEALTH_REGEN_FRACTION).max(0.0)
}

fn motor_sample(key: u64, channel: u64) -> f32 {
    let bits = mix_u64(key ^ channel.wrapping_mul(0x9E37_79B1_85EB_CA87)) >> 40;
    bits as f32 / (1_u32 << 24) as f32
}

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
