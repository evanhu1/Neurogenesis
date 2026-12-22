use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeMap;
use thiserror::Error;
#[cfg(feature = "instrumentation")]
use types::ActionRecord;
use types::{
    FoodState, MetricsSnapshot, OrganismGenome, OrganismId, OrganismState, Vec3, WorldConfig,
    WorldSnapshot, ORGANISM_RADIUS,
};

use brain::genome;
use space::{Body, Space};

mod metabolism;
mod sensing;
mod space;
#[cfg(feature = "profiling")]
pub use types::profiling;
mod spawn;
mod turn;

#[cfg(test)]
mod tests;

#[derive(Debug, Error)]
pub enum SimError {
    #[error("invalid world config: {0}")]
    InvalidConfig(String),
    #[error("invalid simulation state: {0}")]
    InvalidState(String),
    #[error("world serialization failed: {0}")]
    Serialization(String),
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct Simulation {
    config: WorldConfig,
    experiment_scaled: bool,
    turn: u64,
    seed: u64,
    plant_rng: ChaCha8Rng,
    founder_genome_pool: Vec<OrganismGenome>,
    next_organism_id: u64,
    next_food_id: u64,
    organisms: Vec<OrganismState>,
    foods: Vec<FoodState>,
    food_regrowth_schedule: BTreeMap<u64, Vec<Vec3>>,
    #[serde(skip)]
    space: Space,
    #[cfg(feature = "instrumentation")]
    #[serde(default)]
    action_records: Vec<ActionRecord>,
    #[serde(skip)]
    pub(crate) cached_thread_pool: std::sync::OnceLock<std::sync::Arc<rayon::ThreadPool>>,
    #[serde(skip)]
    turn_scratch: turn::TurnScratch,
    metrics: MetricsSnapshot,
}

impl Clone for Simulation {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            experiment_scaled: self.experiment_scaled,
            turn: self.turn,
            seed: self.seed,
            plant_rng: self.plant_rng.clone(),
            founder_genome_pool: self.founder_genome_pool.clone(),
            next_organism_id: self.next_organism_id,
            next_food_id: self.next_food_id,
            organisms: self.organisms.clone(),
            foods: self.foods.clone(),
            space: self.space.clone(),
            food_regrowth_schedule: self.food_regrowth_schedule.clone(),
            #[cfg(feature = "instrumentation")]
            action_records: self.action_records.clone(),
            cached_thread_pool: std::sync::OnceLock::new(),
            turn_scratch: turn::TurnScratch::default(),
            metrics: self.metrics.clone(),
        }
    }
}

fn valid_genome_in_world(genome: &OrganismGenome, config: &WorldConfig) -> bool {
    genome::valid_genome(genome)
        && (genome.plasticity.hebb_eta_gain * config.learning.juvenile_eta_scale).is_finite()
}

impl Simulation {
    pub fn new(config: WorldConfig, seed: u64) -> Result<Self, SimError> {
        Self::new_with_founder_genome_pool(config, seed, Vec::new())
    }

    pub fn new_with_founder_genome_pool(
        config: WorldConfig,
        seed: u64,
        founder_genome_pool: Vec<OrganismGenome>,
    ) -> Result<Self, SimError> {
        config::validate_world_config(&config).map_err(SimError::InvalidConfig)?;
        if !founder_genome_pool
            .iter()
            .all(|g| valid_genome_in_world(g, &config))
        {
            return Err(SimError::InvalidConfig("invalid founder genome".into()));
        }

        let mut sim = Self {
            experiment_scaled: false,
            config,
            turn: 0,
            seed,
            plant_rng: ChaCha8Rng::seed_from_u64(seed),
            founder_genome_pool,
            next_organism_id: 0,
            next_food_id: 0,
            organisms: Vec::new(),
            foods: Vec::new(),
            space: Space::default(),
            food_regrowth_schedule: BTreeMap::new(),
            #[cfg(feature = "instrumentation")]
            action_records: Vec::new(),
            cached_thread_pool: std::sync::OnceLock::new(),
            turn_scratch: turn::TurnScratch::default(),
            metrics: MetricsSnapshot::default(),
        };

        sim.reset(None);
        Ok(sim)
    }

    pub fn config(&self) -> &WorldConfig {
        &self.config
    }

    pub fn experiment_scaled(&self) -> bool {
        self.experiment_scaled
    }

    pub fn set_experiment_scaled(&mut self, scaled: bool) {
        self.experiment_scaled = scaled;
    }

    pub fn regrowing_plants(&self) -> usize {
        self.food_regrowth_schedule.values().map(Vec::len).sum()
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn turn(&self) -> u64 {
        self.turn
    }

    pub fn snapshot(&self) -> WorldSnapshot {
        debug_assert!(self
            .organisms
            .windows(2)
            .all(|window| window[0].id < window[1].id));
        debug_assert!(self
            .foods
            .windows(2)
            .all(|window| window[0].id < window[1].id));
        let organisms = self.organisms.clone();
        let foods = self.foods.clone();
        WorldSnapshot {
            turn: self.turn,
            rng_seed: self.seed,
            config: self.config.clone(),
            organisms,
            foods,
            metrics: self.metrics.clone(),
        }
    }

    pub fn reset(&mut self, seed: Option<u64>) {
        self.seed = seed.unwrap_or(self.seed);
        self.plant_rng = ChaCha8Rng::seed_from_u64(self.seed);
        self.turn = 0;
        self.next_organism_id = 0;
        self.next_food_id = 0;
        self.organisms.clear();
        self.foods.clear();
        self.space = Space::new(&self.config);
        self.food_regrowth_schedule.clear();
        #[cfg(feature = "instrumentation")]
        self.action_records.clear();
        self.metrics = MetricsSnapshot::default();
        self.seed_initial_food_supply();
        self.spawn_initial_population();
        self.refresh_population_metrics();
    }

    pub fn advance_n(&mut self, count: u32) {
        self.parallel_pool().install(|| {
            for _ in 0..count {
                let _ = self.run_tick();
            }
        });
    }

    pub fn save<W: std::io::Write>(&self, writer: W) -> Result<(), SimError> {
        ciborium::into_writer(self, writer).map_err(|e| SimError::Serialization(e.to_string()))
    }

    pub fn load<R: std::io::Read>(reader: R) -> Result<Self, SimError> {
        let mut sim: Self =
            ciborium::from_reader(reader).map_err(|e| SimError::Serialization(e.to_string()))?;
        sim.space = sim.validated_space()?;
        Ok(sim)
    }

    pub fn organism(&self, id: OrganismId) -> Option<&OrganismState> {
        self.organisms
            .binary_search_by_key(&id, |organism| organism.id)
            .ok()
            .map(|idx| &self.organisms[idx])
    }

    pub fn organisms(&self) -> &[OrganismState] {
        &self.organisms
    }

    pub fn foods(&self) -> &[FoodState] {
        &self.foods
    }

    pub fn metrics(&self) -> &MetricsSnapshot {
        &self.metrics
    }

    #[cfg(feature = "instrumentation")]
    pub fn action_records(&self) -> &[ActionRecord] {
        &self.action_records
    }

    #[cfg(feature = "instrumentation")]
    pub fn action_record(&self, id: OrganismId) -> Option<&ActionRecord> {
        self.action_records
            .binary_search_by_key(&id, |record| record.organism_id)
            .ok()
            .map(|index| &self.action_records[index])
    }

    #[cfg(feature = "instrumentation")]
    pub fn clear_action_records(&mut self) {
        self.action_records.clear();
    }

    #[cfg(feature = "instrumentation")]
    pub(crate) fn record_consumption_counts(
        &mut self,
        organism_idx: usize,
        kind: types::FoodKind,
        total: u64,
        plant: u64,
        prey: u64,
    ) {
        if let Some(record) = self.action_records.get_mut(organism_idx) {
            record.meal = Some(kind);
            record.mouth_succeeded = true;
            record.consumptions_count = total;
            record.plant_consumptions_count = plant;
            record.prey_consumptions_count = prey;
        }
    }

    fn add_organism(&mut self, organism: OrganismState) {
        debug_assert!(!self.space.blocked(organism.position, ORGANISM_RADIUS));
        self.space.insert(Body::organism(&organism));
        self.organisms.push(organism);
    }

    fn debug_assert_consistent_state(&self) {
        debug_assert_eq!(self.space.len, self.organisms.len() + self.foods.len());
        debug_assert!(self
            .organisms
            .windows(2)
            .all(|pair| pair[0].id < pair[1].id));
        debug_assert!(self.foods.windows(2).all(|pair| pair[0].id < pair[1].id));
    }

    pub fn validate_state(&self) -> Result<(), SimError> {
        if self.space != self.validated_space()? {
            return Err(SimError::InvalidState("stale spatial index".into()));
        }
        Ok(())
    }

    fn validated_space(&self) -> Result<Space, SimError> {
        config::validate_world_config(&self.config).map_err(SimError::InvalidConfig)?;
        if !self
            .founder_genome_pool
            .iter()
            .all(|g| valid_genome_in_world(g, &self.config))
        {
            return Err(SimError::InvalidState("invalid founding population".into()));
        }
        let mut space = Space::new(&self.config);
        let bound = Vec3::splat(space.width);
        let canonical = |p: Vec3| p.cmpge(Vec3::ZERO).all() && p.cmplt(bound).all();
        for (turn, sites) in &self.food_regrowth_schedule {
            if *turn < self.turn || sites.iter().any(|&p| !canonical(p)) {
                return Err(SimError::InvalidState(
                    "invalid plant regrowth schedule".into(),
                ));
            }
        }

        if !self
            .organisms
            .windows(2)
            .all(|window| window[0].id < window[1].id)
        {
            return Err(SimError::InvalidState(
                "organisms must be sorted by ascending id".to_owned(),
            ));
        }

        if !self
            .foods
            .windows(2)
            .all(|window| window[0].id < window[1].id)
        {
            return Err(SimError::InvalidState(
                "foods must be sorted by ascending id".to_owned(),
            ));
        }

        for organism in &self.organisms {
            if !canonical(organism.position)
                || !organism.facing.0.is_normalized()
                || !organism.energy.is_finite()
                || !organism.health.is_finite()
                || !organism.max_health.is_finite()
                || !organism.energy_at_last_sensing.is_finite()
                || !organism.base_metabolic_cost.is_finite()
                || organism.health <= 0.0
                || organism.health > organism.max_health
                || space.blocked(organism.position, types::ORGANISM_RADIUS)
            {
                return Err(SimError::InvalidState(format!(
                    "invalid or overlapping organism {:?}",
                    organism.id
                )));
            }
            space.insert(Body::organism(organism));
            let receptors = organism.genome.topology.visual_receptors.len() as u32;
            let sighted = organism.brain.sensory.iter().all(|n| match n.receptor {
                types::SensoryReceptor::Vision { receptor, .. } => receptor < receptors,
                _ => true,
            });
            if !sighted
                || !brain::valid_brain_layout(&organism.brain)
                || !valid_genome_in_world(&organism.genome, &self.config)
            {
                return Err(SimError::InvalidState(format!(
                    "invalid brain or genome for {:?}",
                    organism.id
                )));
            }
        }
        for f in &self.foods {
            if !canonical(f.position)
                || !f.energy.is_finite()
                || f.energy <= 0.0
                || space.blocked(f.position, types::FOOD_RADIUS)
            {
                return Err(SimError::InvalidState(format!(
                    "invalid or overlapping food {:?}",
                    f.id
                )));
            }
            space.insert(Body::food(f));
        }

        let max_organism_id = self.organisms.iter().map(|o| o.id.0).max().unwrap_or(0);
        if !self.organisms.is_empty() && self.next_organism_id <= max_organism_id {
            return Err(SimError::InvalidState(format!(
                "next_organism_id {} must be greater than max organism id {}",
                self.next_organism_id, max_organism_id
            )));
        }

        let max_food_id = self.foods.iter().map(|f| f.id.0).max().unwrap_or(0);
        if !self.foods.is_empty() && self.next_food_id <= max_food_id {
            return Err(SimError::InvalidState(format!(
                "next_food_id {} must be greater than max food id {}",
                self.next_food_id, max_food_id
            )));
        }

        if self.metrics.organisms != self.organisms.len() as u32 {
            return Err(SimError::InvalidState(format!(
                "metrics.organisms {} does not match organism count {}",
                self.metrics.organisms,
                self.organisms.len()
            )));
        }

        Ok(space)
    }
}
