mod commit;
mod intents;
mod lifecycle;
mod moves;
#[cfg(feature = "instrumentation")]
mod record;

use crate::organism::{mix_u64, motor_sample};
#[cfg(feature = "instrumentation")]
use crate::parts::ActionRecord;
use crate::parts::{
    ActionType, Choice, Environment as _, Food, FoodKind, Genome as _, Limits, MetricsSnapshot,
    MouthAction, Organism as _, Presence, Reproduction as _, Surroundings,
};
use crate::vicinity::Vicinity;
#[cfg(feature = "profiling")]
use crate::{profiling, profiling::TurnPhase};
use crate::{Environment, Neurogenesis, OrganismState, Reproduction, World};
use kernel::{
    swept_distance_squared, EntityId, ItemId, OrganismId, Orientation, Quat, RgbColor, Space, Vec3,
    ORGANISM_RADIUS,
};
use rayon::prelude::*;
#[cfg(feature = "profiling")]
use std::time::Instant;

const RNG_TURN_MIX: u64 = 0x9E37_79B9_7F4A_7C15;
const RNG_ORGANISM_MIX: u64 = 0xBF58_476D_1CE4_E5B9;
const RNG_PREY_MIX: u64 = 0x2545_F491_4F6C_DD1D;
const INTENT_PARALLEL_MIN_LEN: usize = 16;

#[derive(Debug)]
struct Decision {
    birth_site: Option<Vec3>,
    splits: bool,
    facing: Orientation,
    thrust: f32,
    to: Vec3,
    travel: Option<Vec3>,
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
    bodies: Vec<Presence>,
    near_bodies: Vicinity<{ Presence::TRAITS }>,
    near_foods: Vicinity<{ FoodKind::COUNT }>,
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

        world.metrics = MetricsSnapshot {
            turns: world.turn() + 1,
            total_consumptions: world.metrics.total_consumptions,
            ..MetricsSnapshot::default()
        };
        profile_turn_phase!(TurnPhase::Lifecycle, { self.lifecycle_phase(world) });
        let decisions =
            profile_turn_phase!(TurnPhase::Intents, { self.evaluate_controllers(world) });
        profile_turn_phase!(TurnPhase::Reproduction, {
            self.resolve_births(world, &decisions)
        });
        profile_turn_phase!(TurnPhase::MoveResolution, {
            self.resolve_moves(world, &decisions)
        });
        profile_turn_phase!(TurnPhase::Commit, { self.commit_phase(world, &decisions) });
        world.metrics.organisms = world.organisms().len() as u32;
        self.scratch.decisions = decisions;

        #[cfg(feature = "profiling")]
        profiling::record_tick_total(turn_started.elapsed());
    }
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
