use crate::parts::{self, Constants, Environment as _, Food, FoodKind, Sunlight};
use crate::World;
use kernel::{wrap, RgbColor, Vec3, ITEM_RADIUS};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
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
const FERTILITY_NOISE_SCALE: f32 = 0.05;
const SITES_PER_UNIT: f32 = 0.06;
const SPROUTING_ATTEMPTS: usize = 64;
const SHORE: f32 = 1.5;
const SINKING: f32 = 0.15;
const VENT_COLONY: usize = 20;
const VENT_SPREAD: f32 = 2.5;
const VENT_REACH: f32 = 4.0 * VENT_SPREAD;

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
    pub corpse_rot_rate: f32,
    pub water_clarity: f32,
    pub day_length: u32,
    pub vents: u32,
}

impl Default for EnvironmentSettings {
    fn default() -> Self {
        Self {
            world_width: 128,
            num_organisms: 4000,
            food_energy: 300.0,
            food_regrowth_interval: 70,
            food_regrowth_jitter: 20,
            food_fertility_threshold: 0.5,
            food_fertility_jitter_strength: 3.0,
            corpse_rot_rate: 0.015,
            water_clarity: 30.0,
            day_length: 120,
            vents: 8,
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
        if !(0.0..=1.0).contains(&self.corpse_rot_rate) {
            return Err("corpse_rot_rate must be in [0, 1]".to_owned());
        }
        if !self.water_clarity.is_finite() || self.water_clarity <= 0.0 {
            return Err("water_clarity must be finite and greater than zero".to_owned());
        }
        if self.day_length == 0 {
            return Err("day_length must be greater than zero".to_owned());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Sea {
    rng: ChaCha8Rng,
    vents: Vec<Vec3>,
    pub(crate) regrowth: BTreeMap<u64, Vec<Vec3>>,
}

impl parts::Environment for Sea {
    type Settings = EnvironmentSettings;

    fn width(settings: &EnvironmentSettings) -> u32 {
        settings.world_width
    }

    fn founders(settings: &EnvironmentSettings) -> u32 {
        settings.num_organisms
    }

    fn begin(settings: &EnvironmentSettings, world: &mut World) -> Self {
        let width = world.width();
        let mut sea = Self {
            rng: ChaCha8Rng::seed_from_u64(world.seed()),
            vents: Vec::new(),
            regrowth: BTreeMap::new(),
        };
        sea.open_vents(settings, world);
        let mut sites = ChaCha8Rng::seed_from_u64(world.seed() ^ FERTILITY_SEED_MIX);
        let mut jitter = ChaCha8Rng::seed_from_u64(world.seed() ^ FERTILITY_JITTER_SEED_MIX);
        let fertility = Noise::new(world.seed(), width, FERTILITY_NOISE_SCALE);
        let lit_depth = settings.water_clarity.min(width);
        for _ in 0..(width * width * lit_depth * SITES_PER_UNIT) as u32 {
            let position = sunlit_place(settings, width, &mut sites);
            if fertility.sprouts(settings, position, jitter.random())
                && !world.space().blocked(position, ITEM_RADIUS)
            {
                sea.grow_plant(settings, world, position);
            }
        }
        sea
    }

    fn renew(&mut self, settings: &EnvironmentSettings, world: &mut World) {
        self.rot(settings, world);
        sink(world);
        let next_turn = world.turn().saturating_add(1);
        let mut blocked = Vec::new();
        while self
            .regrowth
            .first_key_value()
            .is_some_and(|(&due, _)| due <= next_turn)
        {
            let (_, positions) = self.regrowth.pop_first().unwrap();
            for eaten in positions {
                let position = self.sprouting_site(settings, world, eaten);
                if world.space().blocked(position, ITEM_RADIUS) {
                    blocked.push(eaten);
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

    fn vents(&self) -> &[Vec3] {
        &self.vents
    }

    fn fertility(&self, settings: &EnvironmentSettings, position: Vec3) -> f32 {
        match self.vent_near(position, settings.world_width as f32) {
            Some(_) => 1.0,
            None => Self::sunlight(settings, 0).at(position),
        }
    }

    fn sunlight(settings: &EnvironmentSettings, turn: u64) -> Sunlight {
        let hour = (turn % u64::from(settings.day_length)) as f32 / settings.day_length as f32;
        Sunlight {
            hour,
            brightness: 0.5 + 0.5 * (hour * std::f32::consts::TAU).cos(),
            surface: settings.world_width as f32,
            clarity: settings.water_clarity,
        }
    }

    fn confine(position: Vec3, width: f32) -> Vec3 {
        let shore = SHORE.min(width / 6.0);
        let (floor, surface) = (shore, width - shore);
        let y = if position.y > surface {
            2.0 * surface - position.y
        } else if position.y < floor {
            2.0 * floor - position.y
        } else {
            position.y
        };
        wrap(position.with_y(y.clamp(floor, surface)), width)
    }
}

impl Sea {
    fn rot(&mut self, settings: &EnvironmentSettings, world: &mut World) {
        let corpses = world.items().iter().filter(|i| i.kind == FoodKind::Corpse);
        let rotten = corpses.filter(|_| self.rng.random::<f32>() < settings.corpse_rot_rate);
        for id in rotten.map(|corpse| corpse.id).collect::<Vec<_>>() {
            world.take(id);
        }
        world.clear_removed();
    }

    fn open_vents(&mut self, settings: &EnvironmentSettings, world: &mut World) {
        let width = world.width();
        for _ in 0..settings.vents {
            let [x, z] = std::array::from_fn(|_| self.rng.random_range(0.0..width));
            let vent = Self::confine(Vec3::new(x, 0.0, z), width);
            self.vents.push(vent);
            for _ in 0..VENT_COLONY {
                let position = self.beside(vent, width);
                if !world.space().blocked(position, ITEM_RADIUS) {
                    self.grow_plant(settings, world, position);
                }
            }
        }
    }

    fn vent_near(&self, position: Vec3, width: f32) -> Option<Vec3> {
        let near = |vent: &Vec3| {
            let apart = position - vent;
            let around = width * (apart / width).round().with_y(0.0);
            (apart - around).length() < VENT_REACH
        };
        self.vents.iter().copied().find(near)
    }

    fn beside(&mut self, vent: Vec3, width: f32) -> Vec3 {
        let drift = std::array::from_fn(|_| StandardNormal.sample(&mut self.rng));
        let drift = VENT_SPREAD * Vec3::from_array(drift);
        Self::confine(vent + drift.with_y(drift.y.abs()), width)
    }

    fn sprouting_site(
        &mut self,
        settings: &EnvironmentSettings,
        world: &World,
        eaten: Vec3,
    ) -> Vec3 {
        let width = world.width();
        if let Some(vent) = self.vent_near(eaten, width) {
            return self.beside(vent, width);
        }
        if world.items().is_empty() {
            return eaten;
        }
        let fertility = Noise::new(world.seed(), width, FERTILITY_NOISE_SCALE);
        for _ in 0..SPROUTING_ATTEMPTS {
            let place = sunlit_place(settings, width, &mut self.rng);
            if fertility.sprouts(settings, place, self.rng.random()) {
                return place;
            }
        }
        eaten
    }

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

fn sunlit_place(settings: &EnvironmentSettings, width: f32, rng: &mut ChaCha8Rng) -> Vec3 {
    let [x, z, luck] = std::array::from_fn(|_| rng.random::<f32>());
    let depth = (-settings.water_clarity * (1.0 - luck).ln()).min(width);
    Sea::confine(Vec3::new(x * width, width - depth, z * width), width)
}

fn sink(world: &mut World) {
    for index in 0..world.items().len() {
        let corpse = &world.items()[index];
        if corpse.kind == FoodKind::Corpse {
            let to = Sea::confine(corpse.position - SINKING * Vec3::Y, world.width());
            if to.y < corpse.position.y && !world.space().blocked(to, ITEM_RADIUS) {
                world.drift(index, to);
            }
        }
    }
}

struct Noise {
    seed: u64,
    period: u32,
    scale: f32,
}

impl Noise {
    fn new(world_seed: u64, width: f32, frequency: f32) -> Self {
        let seed = world_seed ^ FERTILITY_SEED_MIX;
        let period = (width * frequency).round().max(1.0) as u32;
        Self {
            seed,
            period,
            scale: period as f32 / width,
        }
    }

    fn sprouts(&self, settings: &EnvironmentSettings, position: Vec3, luck: f32) -> bool {
        let patchiness = settings.food_fertility_jitter_strength - 1.0;
        let value = self.at(position) * (0.5 + luck) * luck.powf(patchiness);
        value >= settings.food_fertility_threshold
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
