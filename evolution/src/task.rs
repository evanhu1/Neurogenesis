use anyhow::Result;
use rayon::prelude::*;
use serde::Serialize;
use types::{OrganismGenome, SensoryReceptor, Symbol};

#[derive(Debug, Default, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct TaskWorkReport {
    pub brain_synapse_operations: u64,
}

/// Brain-interface policy used by generic structural mutation.
pub trait GenomeTask: Sync {
    fn sensor_enabled(&self, sensor: SensoryReceptor) -> bool;
    fn action_enabled(&self, symbol: Symbol) -> bool;
    fn action_feedback_enabled(&self) -> bool;
    fn value_prediction_enabled(&self) -> bool;

    /// Whether evaluation changes expressed weights within a lifetime. This
    /// prevents inert tasks from consuming search variation in learning genes.
    fn lifetime_learning_enabled(&self) -> bool;

    /// Whether founders need predictive-coding feedback channel machinery.
    fn predictive_coding_enabled(&self) -> bool;
}

#[derive(Debug, Clone, Serialize)]
pub struct ResourceLifetimeOutcome<E> {
    pub evaluation: E,
    /// Physical resource units consumed during the evaluation. Each unit is
    /// one reproductive ticket; the outer loop never interprets task metrics.
    pub reproductive_tickets: u64,
    pub work: TaskWorkReport,
}

/// A task ecology emits binary, repeatable solve events rather than a scalar
/// fitness. Each genome receives the same task-defined panel of uninterrupted
/// physical lifetimes. Reproduction occurs only after every lifetime has ended,
/// and offspring begin the next generation with freshly expressed runtime state.
pub trait ResourceEcologyTask: GenomeTask {
    type Config: Clone + Serialize;
    type LifetimeState: Send;
    type LifetimeEvaluation: Clone + Serialize + Send + Sync;
    type AuditEvaluation: Clone + Serialize + Send + Sync;

    fn name(&self) -> &'static str;
    fn objective(&self) -> &'static str;
    fn config(&self) -> Self::Config;
    /// Independent physical lifetimes used to estimate one genome's resource
    /// production. Every genome in a generation receives the same panel.
    fn evaluation_lifetimes(&self) -> usize {
        1
    }
    fn validate(&self) -> Result<()>;

    fn initialize_lifetime(
        &self,
        genome: &OrganismGenome,
        individual_id: u64,
        run_seed: u64,
        generation: u32,
    ) -> Result<Self::LifetimeState>;

    fn evaluate_lifetime(
        &self,
        genome: &OrganismGenome,
        state: &mut Self::LifetimeState,
        individual_id: u64,
    ) -> Result<ResourceLifetimeOutcome<Self::LifetimeEvaluation>>;

    /// Evaluate an entire population in one call. The default implementation
    /// runs the historical per-genome path (initialize + evaluate inside one
    /// population-level parallel join). Tasks whose lifetimes decompose into
    /// many independent instances can override this with a population-wide
    /// flattened schedule: fewer, larger joins and better work stealing.
    fn evaluate_population(
        &self,
        genomes: &[&OrganismGenome],
        ids: &[u64],
        run_seed: u64,
        generation: u32,
        pool: &rayon::ThreadPool,
    ) -> Result<Vec<ResourceLifetimeOutcome<Self::LifetimeEvaluation>>>
    where
        Self: Sized,
    {
        Self::evaluate_population_default(self, genomes, ids, run_seed, generation, pool)
    }

    /// The historical per-genome evaluation path, callable from overrides that
    /// want to fall back for small panels.
    fn evaluate_population_default(
        &self,
        genomes: &[&OrganismGenome],
        ids: &[u64],
        run_seed: u64,
        generation: u32,
        pool: &rayon::ThreadPool,
    ) -> Result<Vec<ResourceLifetimeOutcome<Self::LifetimeEvaluation>>>
    where
        Self: Sized,
    {
        pool.install(|| {
            genomes
                .par_iter()
                .zip(ids)
                .map(|(genome, id)| {
                    let mut state = self.initialize_lifetime(genome, *id, run_seed, generation)?;
                    self.evaluate_lifetime(genome, &mut state, *id)
                })
                .collect()
        })
    }

    fn audit(
        &self,
        genome: &OrganismGenome,
        cohort: &str,
        audit_seed: u64,
    ) -> Result<Self::AuditEvaluation>;

    /// Stable development score used only to retain the best observed
    /// representative for final sealed evaluation. It never affects tickets.
    fn audit_score(&self, audit: &Self::AuditEvaluation) -> f64;

    fn audit_due(&self, generation: u32, total_generations: u32) -> bool {
        generation + 1 == total_generations
    }
}
