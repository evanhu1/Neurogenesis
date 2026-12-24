mod environment;
mod genome;
mod organism;
pub mod parts;
mod settings;
#[cfg(test)]
mod tests;
mod turn;
mod water;

pub use environment::{blooms, Bloom};
pub use genome::{Genome, Link};
pub use organism::{fit, hue};
pub use parts::{Food, FoodKind, Life};
pub use settings::Settings;

use kernel::{Orientation, Quat, Universe, ORGANISM_RADIUS};
use organism::{newborn, RIPE};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use water::Water;

pub type OrganismState = kernel::Organism<Genome, Life>;
pub type World = kernel::World<Neurogenesis>;
pub type Simulation = kernel::Simulation<Neurogenesis>;
pub type TickDelta = kernel::TickDelta<Genome, Life, FoodKind>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Neurogenesis {
    water: Water,
}

impl Universe for Neurogenesis {
    const NAME: &'static str = "neurogenesis";
    type Settings = Settings;
    type Genome = Genome;
    type Life = Life;
    type Kind = FoodKind;

    fn validate(settings: &Settings) -> Result<(), String> {
        settings.validate()
    }

    fn width(settings: &Settings) -> u32 {
        settings.world_width
    }

    fn start(settings: &Settings, founders: &[Genome], world: &mut World) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(world.seed());
        for _ in 0..settings.founders {
            let genome = match founders {
                [] => Genome::default(),
                some => some[rng.random_range(0..some.len())].clone(),
            };
            let place = environment::anywhere(world.width(), &mut rng);
            let [x, y, z, w] = std::array::from_fn(|_| genome::normal(&mut rng));
            let facing = Orientation(Quat::from_xyzw(x, y, z, w).normalize());
            if !world.space().blocked(place, ORGANISM_RADIUS) {
                world.found(newborn(genome, place, facing, 0.5 * RIPE));
            }
        }
        Self {
            water: Water::new(world.width()),
        }
    }

    fn step(&mut self, settings: &Settings, world: &mut World) {
        self.run_turn(settings, world);
    }
}
