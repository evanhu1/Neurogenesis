use crate::{Kind, Richness, SimError, Simulation, Universe};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct Rollout {
    pub seed: u64,
    pub turns: u64,
    pub richness: i64,
    pub new_kinds: usize,
    pub lucky_kinds: usize,
    pub births: u64,
    pub population: usize,
    pub kinds: Vec<Kind>,
}

struct Life {
    kinds: Vec<Kind>,
    births: u64,
    population: usize,
}

pub fn rollout<U: Universe>(
    settings: U::Settings,
    seed: u64,
    turns: u64,
) -> Result<Rollout, SimError> {
    let mut world = Simulation::<U>::new(settings, seed)?;
    world.set_threads(1);
    let mut twin = world.clone();
    twin.swap_inheritance();
    let (life, luck) = std::thread::scope(|scope| {
        let twin = scope.spawn(|| live(twin, turns));
        (live(world, turns), twin.join().expect("twin world"))
    });
    Ok(Rollout {
        seed,
        turns,
        richness: life.kinds.len() as i64 - luck.kinds.len() as i64,
        new_kinds: life.kinds.len(),
        lucky_kinds: luck.kinds.len(),
        births: life.births,
        population: life.population,
        kinds: life.kinds,
    })
}

fn live<U: Universe>(mut sim: Simulation<U>, turns: u64) -> Life {
    let mut richness = Richness::new(sim.organisms().len());
    let mut births = 0;
    for _ in 0..turns {
        if sim.organisms().is_empty() {
            break;
        }
        let delta = sim.tick();
        births += delta.reproduction_events.len() as u64;
        richness.observe(&delta);
    }
    let living = sim.organisms().iter().map(|organism| organism.id.0);
    Life {
        kinds: richness.new_kinds(living),
        births,
        population: sim.organisms().len(),
    }
}
