mod brain;
mod environment;
mod genome;
mod mutation;
mod organism;
pub mod parts;
#[cfg(feature = "profiling")]
pub mod profiling;
mod reproduction;
mod sensing;
mod settings;
mod turn;
pub mod vicinity;

#[cfg(test)]
mod tests;

pub use brain::LearningSettings;
pub use environment::{EnvironmentSettings, Sea};
pub use genome::{GenomeSettings, OrganismGenome};
pub use mutation::MutationRates;
pub use organism::OrganismSettings;
pub use parts::{
    ActionRecord, ActionType, BrainState, Food, FoodKind, Life, LifecycleGenes, MetricsSnapshot,
    MotorCommand, MouthAction, Signal, Smell,
};
pub use reproduction::Splitting;
pub use settings::Settings;

pub type Environment = Sea;
pub type Genome = OrganismGenome;
pub type Mutation = MutationRates;
pub type Brain = BrainState;
pub type Reproduction = Splitting;
pub type OrganismState = kernel::Organism<Genome, Life>;

pub type World = kernel::World<Neurogenesis>;
pub type Simulation = kernel::Simulation<Neurogenesis>;
pub type TickDelta = kernel::TickDelta<FoodKind, MetricsSnapshot>;

use kernel::{Newborn, OrganismId, Orientation, Quat, Universe, Vec3, ORGANISM_RADIUS};
use parts::{
    Constants, Environment as _, Genome as _, Limits, Organism as _, Reproduction as _, Sunlight,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

const FOUNDER_PLACEMENT_ATTEMPTS: usize = 64;
const STOCKS: u32 = 24;

#[derive(Debug, Serialize, Deserialize)]
pub struct Neurogenesis {
    settings: Settings,
    environment: Environment,
    #[cfg(feature = "instrumentation")]
    #[serde(default)]
    action_records: Vec<ActionRecord>,
    #[serde(skip)]
    scratch: turn::TurnScratch,
}

impl Clone for Neurogenesis {
    fn clone(&self) -> Self {
        Self {
            settings: self.settings.clone(),
            environment: self.environment.clone(),
            #[cfg(feature = "instrumentation")]
            action_records: self.action_records.clone(),
            scratch: turn::TurnScratch::default(),
        }
    }
}

impl Universe for Neurogenesis {
    const NAME: &'static str = "neurogenesis";
    type Settings = Settings;
    type Genome = Genome;
    type Life = Life;
    type Kind = FoodKind;
    type Metrics = MetricsSnapshot;

    fn width(settings: &Settings) -> u32 {
        Environment::width(&settings.environment)
    }

    fn start(settings: Settings, founders: &[Genome], world: &mut World) -> Result<Self, String> {
        settings.validate()?;
        if !founders.iter().all(|genome| genome.valid()) {
            return Err("invalid founder genome".into());
        }
        let universe = Self {
            environment: Environment::begin(&settings.environment, world),
            settings,
            #[cfg(feature = "instrumentation")]
            action_records: Vec::new(),
            scratch: turn::TurnScratch::default(),
        };
        universe.settle_founders(world, founders);
        universe.validate(world)?;
        Ok(universe)
    }

    fn step(&mut self, world: &mut World) {
        self.run_turn(world);
    }

    fn settings(&self) -> &Settings {
        &self.settings
    }

    fn settings_mut(&mut self) -> &mut Settings {
        &mut self.settings
    }

    fn validate(&self, world: &World) -> Result<(), String> {
        self.settings.validate()?;
        match world.organisms().iter().find(|o| !o.valid(&self.settings)) {
            Some(organism) => Err(format!("invalid organism {:?}", organism.id)),
            None => Ok(()),
        }
    }
}

impl Neurogenesis {
    pub fn environment(&self) -> &Environment {
        &self.environment
    }

    pub fn sunlight(&self, turn: u64) -> Sunlight {
        Environment::sunlight(&self.settings.environment, turn)
    }

    pub fn limits(&self) -> Limits {
        OrganismState::limits(&self.settings.organism)
    }

    pub fn reproduction_ready(&self, world: &World, organism: &OrganismState) -> bool {
        Reproduction::site(organism, world.space()).is_some()
            && (Reproduction::buds(organism) || Reproduction::mate(organism, world).is_some())
    }

    fn settle_founders(&self, world: &mut World, founders: &[Genome]) {
        let (mut placement, mut genetics) =
            (stream(world, *b"position"), stream(world, *b"founders"));
        for index in 0..Environment::founders(&self.settings.environment) {
            let stock = index % STOCKS;
            let spot = (0..FOUNDER_PLACEMENT_ATTEMPTS)
                .map(|_| {
                    self.environment
                        .habitat(stock, world.width(), &mut placement)
                })
                .find(|&p| !world.space().blocked(p, ORGANISM_RADIUS));
            let Some(position) = spot else {
                continue;
            };
            let genome = if founders.is_empty() {
                let mut shared = ChaCha8Rng::seed_from_u64(world.seed() ^ u64::from(stock));
                let scent = self.environment.home(stock).map(|home| home.scent);
                Genome::founder(&self.settings.genome, scent, &mut shared, &mut genetics)
            } else {
                founders[genetics.random_range(0..founders.len())].clone()
            };
            let facing = random_facing(&mut placement);
            let energy = genome.body().body_mass as f32;
            world.found(self.newborn(genome, position, facing, energy));
        }
        world.metrics.organisms = world.organisms().len() as u32;
    }

    pub(crate) fn spawn_offspring(
        &self,
        world: &mut World,
        parent_idx: usize,
        mate_idx: Option<usize>,
        position: Vec3,
        energy: f32,
    ) -> Option<OrganismId> {
        if world.space().blocked(position, ORGANISM_RADIUS) {
            return None;
        }
        let parent = &world.organisms()[parent_idx];
        let mate = mate_idx.map(|index| &world.organisms()[index]);
        let genome = Reproduction::genome(parent, mate, world.seed(), &self.settings.mutation);
        let facing = parent.facing.opposite();
        let child = self.newborn(genome, position, facing, energy);
        Some(world.birth(parent_idx, child))
    }

    fn newborn(
        &self,
        genome: Genome,
        position: Vec3,
        facing: Orientation,
        energy: f32,
    ) -> Newborn<Genome, Life> {
        Newborn {
            position,
            facing,
            energy,
            color: genome.body().scent,
            life: OrganismState::develop(&genome, &self.settings.organism),
            genome,
        }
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
}

fn stream(world: &World, name: [u8; 8]) -> ChaCha8Rng {
    let mut rng = ChaCha8Rng::seed_from_u64(world.seed());
    rng.set_stream(u64::from_le_bytes(name));
    rng
}

fn random_facing(rng: &mut impl Rng) -> Orientation {
    let u = rng.random::<f32>();
    let (a, b) = (rng.random::<f32>() * std::f32::consts::TAU).sin_cos();
    let (c, d) = (rng.random::<f32>() * std::f32::consts::TAU).sin_cos();
    let s = (1.0 - u).sqrt();
    let t = u.sqrt();
    Orientation(Quat::from_xyzw(a * s, b * s, c * t, d * t).normalize())
}
