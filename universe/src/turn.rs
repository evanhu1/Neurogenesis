use crate::organism::{fit, think};
use crate::parts::{Life, RIPE};
use crate::World;
use kernel::{Newborn, Vec3};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::UnitSphere;
use rayon::prelude::*;

const BITE: f32 = 0.4;
const SWIMMING: f32 = 0.008;
const LEAST: f32 = 0.25 * RIPE;

pub(crate) fn run_turn(world: &mut World, matter: f32) {
    let animals = (0..world.organisms().len()).into_par_iter();
    let lives: Vec<Life> = animals.map(|index| think(index, world)).collect();
    for (o, life) in world.organisms_mut().iter_mut().zip(lives) {
        o.life = life;
    }
    let alive: f32 = world.organisms().iter().map(|o| o.energy).sum();
    let mut dissolved = (matter * world.width().powi(3) - alive).max(0.0);
    let mut rng = ChaCha8Rng::seed_from_u64(world.seed());
    rng.set_stream(world.turn());
    for index in 0..world.organisms().len() {
        feed(world, index, &mut dissolved);
        swim(world, index);
        divide(world, index, &mut rng);
    }
    world.bury(|o| o.energy < LEAST);
}

fn feed(world: &mut World, index: usize, dissolved: &mut f32) {
    let o = &world.organisms()[index];
    let (length, mouth) = (o.energy.cbrt(), o.genome.mouth);
    let surface = length.powi(2);
    let drunk = surface * *dissolved / world.width().powi(3);
    let spent = SWIMMING * o.life.thrust();
    *dissolved += spent - drunk;
    let near = |prey: &usize| world.way(index, *prey).length() < length;
    let prey = o.life.prey.filter(near);
    let bitten = prey.map_or(0.0, |prey| {
        let prey = &mut world.organisms_mut()[prey];
        let bite = BITE * surface * fit(mouth, prey.genome.skin);
        let bitten = bite.min(prey.energy).max(0.0);
        prey.energy -= bitten;
        prey.life.wound += bitten;
        bitten
    });
    let o = &mut world.organisms_mut()[index];
    o.energy += drunk + bitten - spent;
    o.life.meals.water += drunk;
    o.life.meals.prey += bitten;
}

fn swim(world: &mut World, index: usize) {
    let o = &mut world.organisms_mut()[index];
    o.facing = (o.facing + o.life.pull()).normalize_or(o.facing);
    let to = o.position + o.life.thrust() * o.facing;
    world.move_to(index, to);
}

fn divide(world: &mut World, index: usize, rng: &mut impl Rng) {
    let o = &world.organisms()[index];
    if o.energy < RIPE {
        return;
    }
    let facing = Vec3::from_array(rng.sample(UnitSphere));
    let mut child = Newborn {
        position: o.position + facing,
        facing,
        energy: 0.5 * o.energy,
        genome: o.genome.clone(),
        life: Life::default(),
    };
    child.genome.mutate(rng);
    world.birth(index, child);
}
