use crate::{DeltaOf, Kind, Richness, Simulation, Universe};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct Rollout {
    pub seed: u64,
    pub turns: u64,
    pub richness: usize,
    pub late: usize,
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
    let founders = world.organisms().len() as u64;
    let (mut births, mut early) = (0, 0);
    for turn in 0..turns {
        if world.organisms().is_empty() {
            break;
        }
        let delta = world.tick();
        births += delta.reproduction_events.len() as u64;
        if turn < turns / 2 {
            early = births;
        }
        richness.observe(&delta);
        observe(&world, &delta);
    }
    let kinds = richness.new_kinds();
    let late = |kind: &&Kind| kind.founder >= founders + early;
    Rollout {
        seed: world.seed(),
        turns,
        richness: kinds.len(),
        late: kinds.iter().filter(late).count(),
        births,
        population: world.organisms().len(),
    }
}
