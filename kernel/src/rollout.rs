use crate::{Richness, Simulation, TickDelta, Universe};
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
}

struct Life {
    kinds: usize,
    births: u64,
    population: usize,
}

pub fn rollout<U: Universe>(
    mut world: Simulation<U>,
    turns: u64,
    observe: impl FnMut(&Simulation<U>, &TickDelta<U::Kind, U::Metrics>),
) -> Rollout {
    let seed = world.seed();
    world.set_threads(1);
    let mut twin = world.clone();
    twin.swap_inheritance();
    let (life, luck) = std::thread::scope(|scope| {
        let twin = scope.spawn(|| live(twin, turns, |_, _| ()));
        (
            live(world, turns, observe),
            twin.join().expect("twin world"),
        )
    });
    Rollout {
        seed,
        turns,
        richness: life.kinds as i64 - luck.kinds as i64,
        new_kinds: life.kinds,
        lucky_kinds: luck.kinds,
        births: life.births,
        population: life.population,
    }
}

fn live<U: Universe>(
    mut sim: Simulation<U>,
    turns: u64,
    mut observe: impl FnMut(&Simulation<U>, &TickDelta<U::Kind, U::Metrics>),
) -> Life {
    let mut richness = Richness::new(sim.organisms().len());
    let mut births = 0;
    for _ in 0..turns {
        if sim.organisms().is_empty() {
            break;
        }
        let delta = sim.tick();
        births += delta.reproduction_events.len() as u64;
        richness.observe(&delta);
        observe(&sim, &delta);
    }
    let living = sim.organisms().iter().map(|organism| organism.id.0);
    Life {
        kinds: richness.new_kinds(living).len(),
        births,
        population: sim.organisms().len(),
    }
}
