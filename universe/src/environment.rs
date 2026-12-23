use crate::parts::{
    self, latitude, shortest, Constants, Environment as _, Food, FoodKind, Patch, Sunlight,
};
use crate::World;
use kernel::{wrap, RgbColor, Vec3, ITEM_RADIUS};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f32::consts::TAU;

pub const PLANT_COLOR: RgbColor = strain(1.0, 1.0, 1.0);
const PLANKTON: [(RgbColor, f32); 3] = [
    (strain(0.578, 0.211, 0.211), 6.0),
    (strain(0.334, 0.545, 0.121), 14.0),
    (strain(0.334, 0.121, 0.545), 22.0),
];
const BACTERIA: RgbColor = strain(0.088, 0.456, 0.456);
const FADING: f32 = 0.003;
const REMAINS_ENERGY_RETENTION: f32 = 0.80;
const DEPTH: f32 = 48.0;
const SHORE: f32 = 1.5;
const SINKING: f32 = 0.15;
const BLOOM_SPREAD: Vec3 = Vec3::new(8.0, 2.8, 8.0);
const VENT_SPREAD: f32 = 2.5;
const VENT_REACH: f32 = 4.0 * VENT_SPREAD;
const VENT_COLONY: usize = 20;
const HOME_RANGE: f32 = 10.0;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct EnvironmentSettings {
    pub world_width: u32,
    pub num_organisms: u32,
    pub food_energy: f32,
    pub food_regrowth_interval: u32,
    pub food_regrowth_jitter: u32,
    pub blooms: u32,
    pub bloom_size: u32,
    pub bloom_life: u32,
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
            food_regrowth_interval: 35,
            food_regrowth_jitter: 10,
            blooms: 18,
            bloom_size: 220,
            bloom_life: 700,
            corpse_rot_rate: 0.015,
            water_clarity: 16.0,
            day_length: 240,
            vents: 6,
        }
    }
}

impl Constants for EnvironmentSettings {
    fn validate(&self) -> Result<(), String> {
        for (name, value) in [
            ("num_organisms", self.num_organisms),
            ("food_regrowth_interval", self.food_regrowth_interval),
            ("bloom_life", self.bloom_life),
            ("day_length", self.day_length),
        ] {
            if value == 0 {
                return Err(format!("{name} must be greater than zero"));
            }
        }
        for (name, value) in [
            ("food_energy", self.food_energy),
            ("water_clarity", self.water_clarity),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(format!("{name} must be finite and greater than zero"));
            }
        }
        if !(0.0..=1.0).contains(&self.corpse_rot_rate) {
            return Err("corpse_rot_rate must be in [0, 1]".to_owned());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Sea {
    rng: ChaCha8Rng,
    vents: usize,
    patches: Vec<Patch>,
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
        let mut rng = ChaCha8Rng::seed_from_u64(world.seed());
        let width = world.width();
        let vents = (0..settings.vents).map(|_| Patch {
            place: somewhere(width, 0.0, &mut rng),
            scent: BACTERIA,
        });
        let mut patches: Vec<_> = vents.collect();
        patches
            .extend((0..settings.blooms as usize).map(|index| fresh_bloom(index, width, &mut rng)));
        let mut sea = Self {
            rng,
            vents: settings.vents as usize,
            patches,
            regrowth: BTreeMap::new(),
        };
        for index in 0..sea.patches.len() {
            let colony = if index < sea.vents {
                VENT_COLONY
            } else {
                settings.bloom_size as usize
            };
            for _ in 0..colony {
                let (position, scent) = sea.beside(index, width);
                if !grow_plant(settings, world, position, scent) {
                    sea.regrowth.entry(1).or_default().push(position);
                }
            }
        }
        sea
    }

    fn renew(&mut self, settings: &EnvironmentSettings, world: &mut World) {
        self.rot(settings, world);
        sink(world);
        let next_turn = world.turn().saturating_add(1);
        self.drift(settings, world.width(), next_turn);
        let mut blocked = Vec::new();
        while let Some(due) = self.regrowth.first_entry() {
            if *due.key() > next_turn {
                break;
            }
            for eaten in due.remove() {
                let (position, scent) = match self.patch_of(eaten, world.width()) {
                    Some(patch) => self.beside(patch, world.width()),
                    None => (eaten, PLANT_COLOR),
                };
                if !grow_plant(settings, world, position, scent) {
                    blocked.push(eaten);
                }
            }
        }
        if !blocked.is_empty() {
            let next = self.regrowth.entry(next_turn.saturating_add(1));
            next.or_default().append(&mut blocked);
        }
    }

    fn eaten(&mut self, settings: &EnvironmentSettings, turn: u64, food: &Food) {
        if food.kind != FoodKind::Plant {
            return;
        }
        let jitter = i64::from(settings.food_regrowth_jitter);
        let offset = self.rng.random_range(-jitter..=jitter);
        let wait = (i64::from(settings.food_regrowth_interval) + offset).max(1) as u64;
        let due = turn.saturating_add(1).saturating_add(wait);
        self.regrowth.entry(due).or_default().push(food.position);
    }

    fn remains(energy: f32) -> f32 {
        energy * REMAINS_ENERGY_RETENTION
    }

    fn regrowing(&self) -> usize {
        self.regrowth.values().map(Vec::len).sum()
    }

    fn blooms(&self) -> &[Patch] {
        &self.patches[self.vents..]
    }

    fn vents(&self) -> &[Patch] {
        &self.patches[..self.vents]
    }

    fn home(&self, stock: u32) -> Option<&Patch> {
        let index = (stock as usize).checked_rem(self.patches.len())?;
        self.patches.get(index)
    }

    fn habitat(&self, stock: u32, width: f32, rng: &mut impl Rng) -> Vec3 {
        let Some(home) = self.home(stock) else {
            let height = rng.random_range(0.0..width);
            return somewhere(width, height, rng);
        };
        Self::confine(home.place + HOME_RANGE * scatter(rng), width)
    }

    fn sunlight(settings: &EnvironmentSettings, turn: u64) -> Sunlight {
        let hour = (turn % u64::from(settings.day_length)) as f32 / settings.day_length as f32;
        Sunlight {
            hour,
            brightness: 0.5 - 0.5 * (hour * TAU).cos(),
            surface: surface(settings.world_width as f32),
            clarity: settings.water_clarity,
            width: settings.world_width as f32,
        }
    }

    fn confine(position: Vec3, width: f32) -> Vec3 {
        let surface = surface(width);
        let shore = SHORE.min(surface / 6.0);
        let (floor, surface) = (shore, surface - shore);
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
        let gone = world.items().iter().filter(|food| {
            let rate = match food.kind {
                FoodKind::Plant => FADING,
                FoodKind::Corpse => settings.corpse_rot_rate,
            };
            self.rng.random::<f32>() < rate
        });
        for id in gone.map(|food| food.id).collect::<Vec<_>>() {
            let food = world.take(id);
            self.eaten(settings, world.turn(), &food);
        }
        world.clear_removed();
    }

    fn drift(&mut self, settings: &EnvironmentSettings, width: f32, turn: u64) {
        let (blooms, life) = (&mut self.patches[self.vents..], settings.bloom_life);
        let count = blooms.len() as u64;
        for (index, bloom) in blooms.iter_mut().enumerate() {
            let head_start = index as u64 * u64::from(life) / count;
            if (turn + head_start).is_multiple_of(u64::from(life)) {
                *bloom = fresh_bloom(index, width, &mut self.rng);
            }
        }
    }

    fn patch_of(&self, position: Vec3, width: f32) -> Option<usize> {
        let distance = |patch: &Patch| shortest(patch.place - position, width).length();
        let vent = |patch: &Patch| distance(patch) < VENT_REACH;
        self.vents().iter().position(vent).or_else(|| {
            let blooms = self.vents..self.patches.len();
            let distance = |&index: &usize| distance(&self.patches[index]);
            blooms.min_by(|a, b| distance(a).total_cmp(&distance(b)))
        })
    }

    fn beside(&mut self, patch: usize, width: f32) -> (Vec3, RgbColor) {
        let scatter = scatter(&mut self.rng);
        let drift = if patch < self.vents {
            VENT_SPREAD * scatter.with_y(scatter.y.abs())
        } else {
            BLOOM_SPREAD * scatter
        };
        let Patch { place, scent } = self.patches[patch];
        (Self::confine(place + drift, width), scent)
    }
}

const fn strain(r: f32, g: f32, b: f32) -> RgbColor {
    RgbColor { r, g, b }
}

fn grow_plant(
    settings: &EnvironmentSettings,
    world: &mut World,
    position: Vec3,
    scent: RgbColor,
) -> bool {
    let clear = !world.space().blocked(position, ITEM_RADIUS);
    if clear {
        world.place(position, settings.food_energy, FoodKind::Plant, scent);
    }
    clear
}

fn surface(width: f32) -> f32 {
    DEPTH.min(width)
}

fn scatter(rng: &mut impl Rng) -> Vec3 {
    Vec3::from_array(std::array::from_fn(|_| StandardNormal.sample(rng)))
}

fn somewhere(width: f32, height: f32, rng: &mut impl Rng) -> Vec3 {
    let [x, z] = std::array::from_fn(|_| rng.random_range(0.0..width));
    Sea::confine(Vec3::new(x, height, z), width)
}

fn fresh_bloom(index: usize, width: f32, rng: &mut impl Rng) -> Patch {
    let (scent, depth) = PLANKTON[index % PLANKTON.len()];
    loop {
        let place = somewhere(width, surface(width) - depth, rng);
        if rng.random::<f32>() < latitude(place.x, width) {
            return Patch { place, scent };
        }
    }
}

fn sink(world: &mut World) {
    for index in 0..world.items().len() {
        let corpse = &world.items()[index];
        if corpse.kind == FoodKind::Corpse {
            let to = corpse.position - SINKING * Vec3::Y;
            let to = Sea::confine(to, world.width());
            if to.y < corpse.position.y && !world.space().blocked(to, ITEM_RADIUS) {
                world.drift(index, to);
            }
        }
    }
}
