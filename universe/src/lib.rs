use kernel::{Condition, Universe, Vec3};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub mod brain;
mod metabolism;
mod organism;
#[cfg(feature = "profiling")]
pub mod profiling;
mod sensing;
mod settings;
mod spawn;
mod turn;

#[cfg(test)]
mod tests;

pub use organism::*;
pub use settings::*;

pub const INTERACTION_REACH: f32 = 1.45;

pub type OrganismState = kernel::Organism<OrganismGenome, Life>;
pub type World = kernel::World<OrganismGenome, Life>;
pub type Simulation = kernel::Simulation<Neurogenesis>;

#[derive(Debug, Serialize, Deserialize)]
pub struct Neurogenesis {
    settings: Settings,
    plant_rng: ChaCha8Rng,
    food_regrowth_schedule: BTreeMap<u64, Vec<Vec3>>,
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
            plant_rng: self.plant_rng.clone(),
            food_regrowth_schedule: self.food_regrowth_schedule.clone(),
            #[cfg(feature = "instrumentation")]
            action_records: self.action_records.clone(),
            scratch: turn::TurnScratch::default(),
        }
    }
}

impl Universe for Neurogenesis {
    const NAME: &'static str = "neurogenesis";
    type Settings = Settings;
    type Genome = OrganismGenome;
    type Life = Life;

    fn width(settings: &Settings) -> u32 {
        settings.world_width
    }

    fn start(
        settings: Settings,
        founders: &[OrganismGenome],
        world: &mut World,
    ) -> Result<Self, String> {
        settings.validate()?;
        if !founders.iter().all(|g| settings.allows(g)) {
            return Err("invalid founder genome".into());
        }
        let mut universe = Self {
            plant_rng: ChaCha8Rng::seed_from_u64(world.seed()),
            settings,
            food_regrowth_schedule: BTreeMap::new(),
            #[cfg(feature = "instrumentation")]
            action_records: Vec::new(),
            scratch: turn::TurnScratch::default(),
        };
        universe.seed_initial_food_supply(world);
        universe.spawn_initial_population(world, founders);
        Ok(universe)
    }

    fn step(&mut self, world: &mut World) {
        self.run_turn(world);
    }

    fn settings(&self) -> &Settings {
        &self.settings
    }

    fn condition(organism: &OrganismState) -> Condition {
        let life = &organism.life;
        Condition {
            health: life.health,
            max_health: life.max_health,
            damage_taken_last_turn: life.damage_taken_last_turn,
            plant_consumptions_count: life.plant_consumptions_count,
            prey_consumptions_count: life.prey_consumptions_count,
        }
    }

    fn validate(&self, world: &World) -> Result<(), String> {
        self.settings.validate()?;
        let inside =
            |p: &Vec3| p.cmpge(Vec3::ZERO).all() && p.cmplt(Vec3::splat(world.width())).all();
        let mut schedule = self.food_regrowth_schedule.iter();
        if !schedule.all(|(&turn, sites)| turn >= world.turn() && sites.iter().all(inside)) {
            return Err("invalid plant regrowth schedule".into());
        }
        for organism in world.organisms() {
            let life = &organism.life;
            let healthy = life.max_health.is_finite()
                && life.base_metabolic_cost.is_finite()
                && life.health > 0.0
                && life.health <= life.max_health;
            if !healthy {
                return Err(format!("invalid health for {:?}", organism.id));
            }
            let receptors = organism.genome.topology.visual_receptors.len() as u32;
            let sighted = life.brain.sensory.iter().all(|n| match n.receptor {
                SensoryReceptor::Vision { receptor, .. } => receptor < receptors,
                _ => true,
            });
            if !sighted
                || !brain::valid_brain_layout(&life.brain)
                || !self.settings.allows(&organism.genome)
            {
                return Err(format!("invalid brain or genome for {:?}", organism.id));
            }
        }
        Ok(())
    }
}

impl Neurogenesis {
    pub fn regrowing_plants(&self) -> usize {
        self.food_regrowth_schedule.values().map(Vec::len).sum()
    }

    #[cfg(feature = "instrumentation")]
    pub fn action_records(&self) -> &[ActionRecord] {
        &self.action_records
    }

    #[cfg(feature = "instrumentation")]
    pub fn action_record(&self, id: kernel::OrganismId) -> Option<&ActionRecord> {
        self.action_records
            .binary_search_by_key(&id, |record| record.organism_id)
            .ok()
            .map(|index| &self.action_records[index])
    }
}
