use crate::{DeltaOf, Richness, Simulation, Universe};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct Rollout {
    pub seed: u64,
    pub turns: u64,
    pub richness: usize,
    pub births: u64,
    pub population: usize,
}

pub fn rollout<U: Universe>(
    mut world: Simulation<U>,
    turns: u64,
    mut observe: impl FnMut(&Simulation<U>, &DeltaOf<U>),
) -> Rollout {
    world.set_threads(1);
    let mut richness = Richness::new(world.organisms().iter().map(|o| o.position));
    let mut births = 0;
    for _ in 0..turns {
        if world.organisms().is_empty() {
            break;
        }
        let delta = world.tick();
        births += delta.reproduction_events.len() as u64;
        richness.observe(&delta);
        observe(&world, &delta);
    }
    Rollout {
        seed: world.seed(),
        turns,
        richness: richness.new_kinds().len(),
        births,
        population: world.organisms().len(),
    }
}
