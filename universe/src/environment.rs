use crate::parts::{self, Constants, Food, FoodKind};
use crate::World;
use kernel::{RgbColor, Vec3, ITEM_RADIUS};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const PLANT_COLOR: RgbColor = RgbColor {
    r: 0.0,
    g: 1.0,
    b: 0.0,
};
const REMAINS_ENERGY_RETENTION: f32 = 0.80;
const FERTILITY_SEED_MIX: u64 = 0x6A09_E667_F3BC_C909;
const FERTILITY_JITTER_SEED_MIX: u64 = 0x510E_527F_9B05_688C;
const FERTILITY_NOISE_SCALE: f32 = 0.012;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct EnvironmentSettings {
    pub world_width: u32,
    pub num_organisms: u32,
    pub food_energy: f32,
    pub food_regrowth_interval: u32,
    pub food_regrowth_jitter: u32,
    pub food_fertility_threshold: f32,
    pub food_fertility_jitter_strength: f32,
}

impl Default for EnvironmentSettings {
    fn default() -> Self {
        Self {
            world_width: 40,
            num_organisms: 2000,
            food_energy: 80.0,
            food_regrowth_interval: 200,
            food_regrowth_jitter: 50,
            food_fertility_threshold: 0.5,
            food_fertility_jitter_strength: 3.0,
        }
    }
}

impl Constants for EnvironmentSettings {
    fn validate(&self) -> Result<(), String> {
        if self.num_organisms == 0 {
            return Err("num_organisms must be greater than zero".to_owned());
        }
        if !self.food_energy.is_finite() || self.food_energy <= 0.0 {
            return Err("food_energy must be greater than zero".to_owned());
        }
        if self.food_regrowth_interval == 0 {
            return Err("food_regrowth_interval must be greater than zero".to_owned());
        }
        if !(0.0..=1.0).contains(&self.food_fertility_threshold) {
            return Err("food_fertility_threshold must be in [0.0, 1.0]".to_owned());
        }
        if !self.food_fertility_jitter_strength.is_finite()
            || self.food_fertility_jitter_strength < 1.0
        {
            return Err("food_fertility_jitter_strength must be finite and >= 1".to_owned());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Meadow {
    rng: ChaCha8Rng,
    pub(crate) regrowth: BTreeMap<u64, Vec<Vec3>>,
}

impl parts::Environment for Meadow {
    type Settings = EnvironmentSettings;

    fn width(settings: &EnvironmentSettings) -> u32 {
        settings.world_width
    }

    fn founders(settings: &EnvironmentSettings) -> u32 {
        settings.num_organisms
    }

    fn begin(settings: &EnvironmentSettings, world: &mut World) -> Self {
        let mut meadow = Self {
            rng: ChaCha8Rng::seed_from_u64(world.seed()),
            regrowth: BTreeMap::new(),
        };
        let width = world.width();
        let seed = world.seed() ^ FERTILITY_SEED_MIX;
        let mut sites = ChaCha8Rng::seed_from_u64(seed);
        let mut jitter = ChaCha8Rng::seed_from_u64(seed ^ FERTILITY_JITTER_SEED_MIX);
        let fertility = Noise::new(seed, width, FERTILITY_NOISE_SCALE);
        let exponent = settings.food_fertility_jitter_strength - 1.0;
        for _ in 0..world.volume() {
            let position =
                Vec3::from_array(std::array::from_fn(|_| sites.random_range(0.0..width)));
            let sample = jitter.random::<f32>();
            let value = fertility.at(position) * (0.5 + sample) * sample.powf(exponent);
            if value >= settings.food_fertility_threshold
                && !world.space().blocked(position, ITEM_RADIUS)
            {
                meadow.grow_plant(settings, world, position);
            }
        }
        meadow
    }

    fn renew(&mut self, settings: &EnvironmentSettings, world: &mut World) {
        let next_turn = world.turn().saturating_add(1);
        let mut blocked = Vec::new();
        while self
            .regrowth
            .first_key_value()
            .is_some_and(|(&due, _)| due <= next_turn)
        {
            let (_, positions) = self.regrowth.pop_first().unwrap();
            for position in positions {
                if world.space().blocked(position, ITEM_RADIUS) {
                    blocked.push(position);
                } else {
                    self.grow_plant(settings, world, position);
                }
            }
        }
        if !blocked.is_empty() {
            self.regrowth
                .entry(next_turn.saturating_add(1))
                .or_default()
                .append(&mut blocked);
        }
    }

    fn eaten(&mut self, settings: &EnvironmentSettings, turn: u64, food: &Food) {
        if food.kind != FoodKind::Plant {
            return;
        }
        let interval = i64::from(settings.food_regrowth_interval);
        let jitter = i64::from(settings.food_regrowth_jitter);
        let offset = if jitter > 0 {
            self.rng.random_range(-jitter..=jitter)
        } else {
            0
        };
        let due = turn
            .saturating_add(1)
            .saturating_add((interval + offset).max(1) as u64);
        self.regrowth.entry(due).or_default().push(food.position);
    }

    fn remains(energy: f32) -> f32 {
        energy * REMAINS_ENERGY_RETENTION
    }

    fn regrowing(&self) -> usize {
        self.regrowth.values().map(Vec::len).sum()
    }
}

impl Meadow {
    fn grow_plant(&mut self, settings: &EnvironmentSettings, world: &mut World, position: Vec3) {
        const JITTER: f32 = 0.15;
        let mut jitter = |c: f32| c + self.rng.random_range(-JITTER..=JITTER);
        let color = RgbColor {
            r: jitter(PLANT_COLOR.r),
            g: jitter(PLANT_COLOR.g),
            b: jitter(PLANT_COLOR.b),
        };
        world.place(
            position,
            settings.food_energy,
            FoodKind::Plant,
            color.clamped(),
        );
    }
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
