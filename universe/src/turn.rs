use crate::environment::renew;
use crate::organism::{bite, dead, decide, effort, heading, hue, newborn, odors, sense, touched};
use crate::parts::{FoodKind, Life};
use crate::{Neurogenesis, Settings, World};
use kernel::{wrap, EntityId, ORGANISM_RADIUS};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;

const LIFE_KEY: u64 = 0xBF58_476D_1CE4_E5B9;
const MINDS_PER_TASK: usize = 16;

impl Neurogenesis {
    pub(crate) fn run_turn(&mut self, settings: &Settings, world: &mut World) {
        let ahead = self.think(world);
        feed(world, &ahead);
        live(world);
        breed(world);
        swim(world);
        renew(settings, world);
    }

    fn think(&mut self, world: &mut World) -> Vec<Option<EntityId>> {
        let water = &mut self.water;
        for o in world.organisms() {
            water.leak(o.position, o.energy * odors(o.color));
        }
        for food in world.items() {
            water.leak(food.position, food.energy * odors(food.color));
        }
        water.spread();
        let animals = world.organisms().par_iter().with_min_len(MINDS_PER_TASK);
        let (ahead, lives): (Vec<_>, Vec<Life>) = animals
            .map(|o| (touched(o, world.space()), decide(o, sense(o, world, water))))
            .unzip();
        for (o, life) in world.organisms_mut().iter_mut().zip(lives) {
            o.color = hue(life.motors.skin);
            o.life = life;
        }
        ahead
    }
}

fn feed(world: &mut World, ahead: &[Option<EntityId>]) {
    for (index, ahead) in ahead.iter().enumerate() {
        let Some(food) = ahead.filter(|&food| world.is_present(food)) else {
            continue;
        };
        let eater = &world.organisms()[index];
        let (eaten, kind) = match food {
            EntityId::Organism(id) => {
                let prey = world.organism_index(id).expect("indexed body");
                let bite = bite(eater, world.organisms()[prey].color);
                let prey = &mut world.organisms_mut()[prey];
                let eaten = bite.min(prey.energy);
                prey.energy -= eaten;
                prey.life.bitten += eaten;
                (eaten, None)
            }
            EntityId::Item(id) => {
                let food = &world.items()[world.item_index(id).expect("indexed food")];
                let (bite, kind) = (bite(eater, food.color), food.kind);
                (world.nibble(id, bite), Some(kind))
            }
        };
        let eater = &mut world.organisms_mut()[index];
        eater.energy += eaten;
        eater.life.meals.add(kind);
    }
}

fn live(world: &mut World) {
    for index in 0..world.organisms().len() {
        let o = &mut world.organisms_mut()[index];
        o.energy -= effort(o);
        if dead(o) {
            let (place, flesh, scent) = (o.position, o.energy, o.color);
            world.kill(index);
            if flesh > 0.0 {
                world.place(place, flesh, FoodKind::Remains, scent);
            }
        }
    }
    world.clear_removed();
}

fn breed(world: &mut World) {
    for index in 0..world.organisms().len() {
        let parent = &world.organisms()[index];
        let behind = parent.position - parent.facing.forward();
        let place = wrap(behind, world.width());
        if parent.energy < parent.life.motors.ripe || world.space().blocked(place, ORGANISM_RADIUS)
        {
            continue;
        }
        let key = world.seed() ^ parent.id.0.wrapping_mul(LIFE_KEY);
        let mut rng = ChaCha8Rng::seed_from_u64(key);
        rng.set_stream(parent.reproductions_count);
        let mut genome = parent.genome.clone();
        genome.mutate(&mut rng);
        let child = newborn(genome, place, parent.facing.opposite(), 0.5 * parent.energy);
        world.birth(index, child);
    }
}

fn swim(world: &mut World) {
    for index in 0..world.organisms().len() {
        let o = &mut world.organisms_mut()[index];
        o.facing = heading(o);
        let to = o.position + o.life.motors.thrust * o.facing.forward();
        world.move_to(index, to);
    }
}
