mod genome;
mod organism;
pub mod parts;
mod settings;
#[cfg(test)]
mod tests;
mod turn;

pub use genome::Genome;
pub use organism::fit;
pub use parts::Life;
pub use settings::Settings;

use kernel::{Newborn, Universe, Vec3};
use serde::{Deserialize, Serialize};

pub type OrganismState = kernel::Organism<Genome, Life>;
pub type World = kernel::World<Neurogenesis>;
pub type Simulation = kernel::Simulation<Neurogenesis>;
pub type TickDelta = kernel::TickDelta<Genome, Life>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Neurogenesis;

impl Universe for Neurogenesis {
    const NAME: &'static str = "neurogenesis";
    type Settings = Settings;
    type Genome = Genome;
    type Life = Life;

    fn validate(settings: &Settings) -> Result<(), String> {
        settings.validate()
    }

    fn width(settings: &Settings) -> u32 {
        settings.world_width
    }

    fn start(_: &Settings, founders: &[Genome], world: &mut World) -> Self {
        let blank = [Genome::default()];
        let founders = if founders.is_empty() {
            &blank
        } else {
            founders
        };
        let apart = world.width() / founders.len() as f32;
        for (i, genome) in founders.iter().enumerate() {
            world.found(Newborn {
                position: i as f32 * apart * Vec3::X,
                facing: Vec3::X,
                energy: parts::RIPE,
                genome: genome.clone(),
                life: Life::default(),
            });
        }
        Self
    }

    fn step(&mut self, settings: &Settings, world: &mut World) {
        turn::run_turn(world, settings.matter);
    }
}
