use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

#[derive(Clone, Copy, Debug)]
pub enum TurnPhase {
    Lifecycle,
    Intents,
    Reproduction,
    MoveResolution,
    Commit,
    Age,
    Spawn,
    ConsistencyCheck,
    MetricsAndDelta,
}

#[derive(Clone, Copy, Debug)]
pub enum BrainStage {
    ScanAhead,
    SensoryEncoding,
    InterSetup,
    InterAccumulation,
    InterActivation,
    ActionAccumulation,
    ActionActivationResolve,
    PlasticitySetup,
    PlasticitySensoryTuning,
    PlasticityInterTuning,
    PlasticityPrune,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PhaseCounterSnapshot {
    pub total_ns: u64,
    pub calls: u64,
}

#[derive(Debug)]
struct AtomicPhaseCounter {
    total_ns: AtomicU64,
    calls: AtomicU64,
}

impl AtomicPhaseCounter {
    const fn new() -> Self {
        Self {
            total_ns: AtomicU64::new(0),
            calls: AtomicU64::new(0),
        }
    }

    fn record(&self, elapsed: Duration) {
        let elapsed_ns = duration_to_ns(elapsed);
        self.total_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
        self.calls.fetch_add(1, Ordering::Relaxed);
    }

    fn reset(&self) {
        self.total_ns.store(0, Ordering::Relaxed);
        self.calls.store(0, Ordering::Relaxed);
    }

    fn snapshot(&self) -> PhaseCounterSnapshot {
        PhaseCounterSnapshot {
            total_ns: self.total_ns.load(Ordering::Relaxed),
            calls: self.calls.load(Ordering::Relaxed),
        }
    }
}

macro_rules! profiling_counters {
    ($($field:ident),+ $(,)?) => {
        #[derive(Clone, Debug, Default)]
        pub struct ProfilingSnapshot {
            $(pub $field: PhaseCounterSnapshot,)+
        }

        struct ProfilingState {
            $($field: AtomicPhaseCounter,)+
        }

        static PROFILING_STATE: ProfilingState = ProfilingState {
            $($field: AtomicPhaseCounter::new(),)+
        };

        pub fn reset() {
            $(PROFILING_STATE.$field.reset();)+
        }

        pub fn snapshot() -> ProfilingSnapshot {
            ProfilingSnapshot {
                $($field: PROFILING_STATE.$field.snapshot(),)+
            }
        }
    };
}

profiling_counters!(
    tick_total,
    lifecycle,
    intents,
    reproduction,
    move_resolution,
    commit,
    age,
    spawn,
    consistency_check,
    metrics_and_delta,
    brain_eval_total,
    brain_plasticity_total,
    brain_scan_ahead,
    brain_sensory_encoding,
    brain_inter_setup,
    brain_inter_accumulation,
    brain_inter_activation,
    brain_action_accumulation,
    brain_action_activation_resolve,
    brain_plasticity_setup,
    brain_plasticity_sensory_tuning,
    brain_plasticity_inter_tuning,
    brain_plasticity_prune,
);

pub fn duration_to_ns(elapsed: Duration) -> u64 {
    elapsed.as_nanos().min(u128::from(u64::MAX)) as u64
}

pub fn record_tick_total(elapsed: Duration) {
    PROFILING_STATE.tick_total.record(elapsed);
}

pub fn record_turn_phase(phase: TurnPhase, elapsed: Duration) {
    match phase {
        TurnPhase::Lifecycle => PROFILING_STATE.lifecycle.record(elapsed),
        TurnPhase::Intents => PROFILING_STATE.intents.record(elapsed),
        TurnPhase::Reproduction => PROFILING_STATE.reproduction.record(elapsed),
        TurnPhase::MoveResolution => PROFILING_STATE.move_resolution.record(elapsed),
        TurnPhase::Commit => PROFILING_STATE.commit.record(elapsed),
        TurnPhase::Age => PROFILING_STATE.age.record(elapsed),
        TurnPhase::Spawn => PROFILING_STATE.spawn.record(elapsed),
        TurnPhase::ConsistencyCheck => PROFILING_STATE.consistency_check.record(elapsed),
        TurnPhase::MetricsAndDelta => PROFILING_STATE.metrics_and_delta.record(elapsed),
    }
}

pub fn record_brain_eval_total(elapsed: Duration) {
    PROFILING_STATE.brain_eval_total.record(elapsed);
}

pub fn record_brain_plasticity_total(elapsed: Duration) {
    PROFILING_STATE.brain_plasticity_total.record(elapsed);
}

pub fn record_brain_stage(stage: BrainStage, elapsed: Duration) {
    match stage {
        BrainStage::ScanAhead => PROFILING_STATE.brain_scan_ahead.record(elapsed),
        BrainStage::SensoryEncoding => PROFILING_STATE.brain_sensory_encoding.record(elapsed),
        BrainStage::InterSetup => PROFILING_STATE.brain_inter_setup.record(elapsed),
        BrainStage::InterAccumulation => PROFILING_STATE.brain_inter_accumulation.record(elapsed),
        BrainStage::InterActivation => PROFILING_STATE.brain_inter_activation.record(elapsed),
        BrainStage::ActionAccumulation => PROFILING_STATE.brain_action_accumulation.record(elapsed),
        BrainStage::ActionActivationResolve => PROFILING_STATE
            .brain_action_activation_resolve
            .record(elapsed),
        BrainStage::PlasticitySetup => PROFILING_STATE.brain_plasticity_setup.record(elapsed),
        BrainStage::PlasticitySensoryTuning => PROFILING_STATE
            .brain_plasticity_sensory_tuning
            .record(elapsed),
        BrainStage::PlasticityInterTuning => PROFILING_STATE
            .brain_plasticity_inter_tuning
            .record(elapsed),
        BrainStage::PlasticityPrune => PROFILING_STATE.brain_plasticity_prune.record(elapsed),
    }
}
