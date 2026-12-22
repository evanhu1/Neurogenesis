use super::*;
use crate::{FERTILITY_JITTER_SEED_MIX, FERTILITY_NOISE_SCALE, FERTILITY_SEED_MIX, PLANT_COLOR};
use kernel::{RgbColor, FOOD_RADIUS};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

pub(crate) const CORPSE_ENERGY_RETENTION: f32 = 0.80;

impl Neurogenesis {
    pub(crate) fn seed_initial_food_supply(&mut self, world: &mut World) {
        let width = world.width();
        let seed = world.seed() ^ FERTILITY_SEED_MIX;
        let mut sites = ChaCha8Rng::seed_from_u64(seed);
        let mut jitter = ChaCha8Rng::seed_from_u64(seed ^ FERTILITY_JITTER_SEED_MIX);
        let fertility = Noise::new(seed, width, FERTILITY_NOISE_SCALE);
        let exponent = self.settings.food_fertility_jitter_strength - 1.0;
        for _ in 0..world.volume() {
            let position = sample_position(&mut sites, width);
            let sample = jitter.random::<f32>();
            let value = fertility.at(position) * (0.5 + sample) * sample.powf(exponent);
            if value >= self.settings.food_fertility_threshold
                && !world.space().blocked(position, FOOD_RADIUS)
            {
                self.grow_plant(world, position);
            }
        }
    }

    pub(crate) fn replenish_food_supply(&mut self, world: &mut World) {
        let next_tick = world.turn().saturating_add(1);
        let mut blocked = Vec::new();
        while self
            .food_regrowth_schedule
            .first_key_value()
            .is_some_and(|(&due, _)| due <= next_tick)
        {
            let (_, positions) = self.food_regrowth_schedule.pop_first().unwrap();
            for position in positions {
                if world.space().blocked(position, FOOD_RADIUS) {
                    blocked.push(position);
                } else {
                    self.grow_plant(world, position);
                }
            }
        }
        if !blocked.is_empty() {
            self.food_regrowth_schedule
                .entry(next_tick.saturating_add(1))
                .or_default()
                .append(&mut blocked);
        }
    }

    pub(crate) fn schedule_food_regrowth(&mut self, turn: u64, position: Vec3) {
        let interval = i64::from(self.settings.food_regrowth_interval);
        let jitter = i64::from(self.settings.food_regrowth_jitter);
        let offset = if jitter > 0 {
            self.plant_rng.random_range(-jitter..=jitter)
        } else {
            0
        };
        let due = turn
            .saturating_add(1)
            .saturating_add((interval + offset).max(1) as u64);
        self.food_regrowth_schedule
            .entry(due)
            .or_default()
            .push(position);
    }

    fn grow_plant(&mut self, world: &mut World, position: Vec3) {
        const JITTER: f32 = 0.15;
        let mut jitter = |c: f32| c + self.plant_rng.random_range(-JITTER..=JITTER);
        let color = RgbColor {
            r: jitter(PLANT_COLOR.r),
            g: jitter(PLANT_COLOR.g),
            b: jitter(PLANT_COLOR.b),
        };
        let energy = self.settings.food_energy;
        world.grow(position, energy, FoodKind::Plant, color.clamped());
    }
}

pub(crate) fn leave_corpse(
    world: &mut World,
    position: Vec3,
    energy: f32,
    color: RgbColor,
) -> bool {
    let retained = energy * CORPSE_ENERGY_RETENTION;
    if retained > 0.0 {
        world.grow(position, retained, FoodKind::Corpse, color);
    }
    retained > 0.0
}

struct Noise {
    seed: u64,
    period: u32,
    scale: f32,
}

impl Noise {
    fn new(seed: u64, width: f32, frequency: f32) -> Self {
        let period = (width * frequency).round().max(1.0) as u32;
        Self {
            seed,
            period,
            scale: period as f32 / width,
        }
    }

    fn at(&self, position: Vec3) -> f32 {
        let v = position * self.scale;
        let base = v.floor();
        let d = v - base;
        let fade = d * d * d * (d * (d * 6.0 - Vec3::splat(15.0)) + Vec3::splat(10.0));
        let corner = |x: u32, y: u32, z: u32| {
            let i = (base.x as u32).wrapping_add(x) % self.period;
            let j = (base.y as u32).wrapping_add(y) % self.period;
            let k = (base.z as u32).wrapping_add(z) % self.period;
            let mut h = self.seed
                ^ u64::from(i).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ u64::from(j).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                ^ u64::from(k).wrapping_mul(0x94D0_49BB_1331_11EB);
            h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let g = (h ^ (h >> 31)) & 15;
            let p = d - Vec3::new(x as f32, y as f32, z as f32);
            let a = if g < 8 { p.x } else { p.y };
            let b = if g < 4 {
                p.y
            } else if g == 12 || g == 14 {
                p.x
            } else {
                p.z
            };
            (if g & 1 == 0 { a } else { -a }) + (if g & 2 == 0 { b } else { -b })
        };
        let lerp = |a: f32, b: f32, t: f32| a + t * (b - a);
        let line = |y, z| lerp(corner(0, y, z), corner(1, y, z), fade.x);
        let plane = |z| lerp(line(0, z), line(1, z), fade.y);
        (0.5 + 0.5 * lerp(plane(0), plane(1), fade.z)).clamp(0.0, 1.0)
    }
}
