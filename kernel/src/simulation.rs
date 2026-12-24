use crate::world::check_width;
use crate::{DeltaOf, Item, OrganismId, OrganismOf, Universe, World};
use rayon::{ThreadPool, ThreadPoolBuilder};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::sync::{Arc, OnceLock};
use thiserror::Error;

pub const DEFAULT_THREADS: u32 = 8;

#[derive(Debug, Error)]
pub enum SimError {
    #[error("invalid universe: {0}")]
    InvalidUniverse(String),
    #[error("invalid simulation state: {0}")]
    InvalidState(String),
    #[error("world serialization failed: {0}")]
    Serialization(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct Simulation<U: Universe> {
    name: String,
    settings: U::Settings,
    universe: U,
    founders: Vec<U::Genome>,
    world: World<U>,
    scaled: bool,
    threads: u32,
    #[serde(skip)]
    pool: OnceLock<Arc<ThreadPool>>,
}

impl<U: Universe> Simulation<U> {
    pub fn new(settings: U::Settings, seed: u64) -> Result<Self, SimError> {
        Self::with_founders(settings, seed, Vec::new())
    }

    pub fn with_founders(
        settings: U::Settings,
        seed: u64,
        founders: Vec<U::Genome>,
    ) -> Result<Self, SimError> {
        let (universe, world) = begin(&settings, seed, &founders)?;
        Ok(Self {
            name: U::NAME.to_owned(),
            settings,
            universe,
            founders,
            world,
            scaled: false,
            threads: DEFAULT_THREADS,
            pool: OnceLock::new(),
        })
    }

    pub fn reset(&mut self, seed: u64) -> Result<(), SimError> {
        (self.universe, self.world) = begin(&self.settings, seed, &self.founders)?;
        Ok(())
    }

    pub fn tick(&mut self) -> DeltaOf<U> {
        self.parallel_pool().install(|| self.run_tick())
    }

    pub fn advance_n(&mut self, count: u32) {
        self.parallel_pool().install(|| {
            for _ in 0..count {
                self.run_tick();
            }
        });
    }

    fn run_tick(&mut self) -> DeltaOf<U> {
        self.world.begin_turn();
        self.universe.step(&self.settings, &mut self.world);
        self.world.end_turn()
    }

    fn parallel_pool(&self) -> Arc<ThreadPool> {
        self.pool
            .get_or_init(|| {
                let pool = ThreadPoolBuilder::new()
                    .num_threads(self.threads.max(1) as usize)
                    .thread_name(|index| format!("universe-worker-{index}"))
                    .build()
                    .expect("failed to build the simulation thread pool");
                Arc::new(pool)
            })
            .clone()
    }

    pub fn save(&self, writer: impl Write) -> Result<(), SimError> {
        ciborium::into_writer(self, writer).map_err(|e| SimError::Serialization(e.to_string()))
    }

    pub fn load(reader: impl Read) -> Result<Self, SimError> {
        let mut sim: Self =
            ciborium::from_reader(reader).map_err(|e| SimError::Serialization(e.to_string()))?;
        if sim.name != U::NAME {
            return Err(SimError::InvalidState(format!(
                "this world runs universe `{}`, but this build runs `{}`",
                sim.name,
                U::NAME
            )));
        }
        sim.world.restore_space()?;
        U::validate(&sim.settings).map_err(SimError::InvalidState)?;
        Ok(sim)
    }

    pub fn validate_state(&self) -> Result<(), SimError> {
        self.world.validate()?;
        U::validate(&self.settings).map_err(SimError::InvalidState)
    }

    pub fn world(&self) -> &World<U> {
        &self.world
    }

    pub fn world_mut(&mut self) -> &mut World<U> {
        &mut self.world
    }

    pub fn settings(&self) -> &U::Settings {
        &self.settings
    }

    pub fn change_settings(&mut self, settings: U::Settings) -> Result<(), SimError> {
        U::validate(&settings).map_err(SimError::InvalidUniverse)?;
        if U::width(&settings) != U::width(&self.settings) {
            return Err(SimError::InvalidUniverse(
                "a living world cannot change its width".into(),
            ));
        }
        self.settings = settings;
        Ok(())
    }

    pub fn threads(&self) -> u32 {
        self.threads
    }

    pub fn set_threads(&mut self, threads: u32) {
        self.threads = threads;
        self.pool = OnceLock::new();
    }

    pub fn scaled(&self) -> bool {
        self.scaled
    }

    pub fn set_scaled(&mut self, scaled: bool) {
        self.scaled = scaled;
    }

    pub fn seed(&self) -> u64 {
        self.world.seed()
    }

    pub fn turn(&self) -> u64 {
        self.world.turn()
    }

    pub fn organisms(&self) -> &[OrganismOf<U>] {
        self.world.organisms()
    }

    pub fn organism(&self, id: OrganismId) -> Option<&OrganismOf<U>> {
        let index = self.world.organism_index(id)?;
        Some(&self.world.organisms()[index])
    }

    pub fn items(&self) -> &[Item<U::Kind>] {
        self.world.items()
    }
}

fn begin<U: Universe>(
    settings: &U::Settings,
    seed: u64,
    founders: &[U::Genome],
) -> Result<(U, World<U>), SimError> {
    U::validate(settings).map_err(SimError::InvalidUniverse)?;
    let width = U::width(settings);
    check_width(width).map_err(SimError::InvalidUniverse)?;
    let mut world = World::new(width, seed);
    let universe = U::start(settings, founders, &mut world);
    Ok((universe, world))
}
