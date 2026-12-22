use super::*;
use config::food_ecology_policy;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use types::{RgbColor, FOOD_RADIUS, PLANT_COLOR};

pub(crate) const CORPSE_ENERGY_RETENTION: f32 = 0.80;

impl Simulation {
    pub(crate) fn seed_initial_food_supply(&mut self) {
        let policy = food_ecology_policy();
        let width = self.space.width;
        let seed = self.seed ^ policy.fertility_seed_mix;
        let mut sites = ChaCha8Rng::seed_from_u64(seed);
        let mut jitter = ChaCha8Rng::seed_from_u64(seed ^ policy.fertility_jitter_seed_mix);
        let fertility = Noise::new(seed, width, policy.fertility_noise_scale as f32);
        let exponent = self.config.food_fertility_jitter_strength - 1.0;
        for _ in 0..self.config.volume() {
            let position = sample_position(&mut sites, width);
            let sample = jitter.random::<f32>();
            let value = fertility.at(position) * (0.5 + sample) * sample.powf(exponent);
            if value >= self.config.food_fertility_threshold
                && !self.space.blocked(position, FOOD_RADIUS)
            {
                self.spawn_food(position, self.config.food_energy, None);
            }
        }
    }

    pub(crate) fn replenish_food_supply(&mut self) -> Vec<FoodState> {
        let mut spawned = Vec::new();
        let next_tick = self.turn.saturating_add(1);
        let mut blocked = Vec::new();
        while self
            .food_regrowth_schedule
            .first_key_value()
            .is_some_and(|(&due, _)| due <= next_tick)
        {
            let (_, positions) = self.food_regrowth_schedule.pop_first().unwrap();
            for position in positions {
                if self.space.blocked(position, FOOD_RADIUS) {
                    blocked.push(position);
                } else {
                    spawned.push(self.spawn_food(position, self.config.food_energy, None));
                }
            }
        }
        if !blocked.is_empty() {
            self.food_regrowth_schedule
                .entry(next_tick.saturating_add(1))
                .or_default()
                .append(&mut blocked);
        }
        spawned
    }

    pub(crate) fn schedule_food_regrowth(&mut self, position: Vec3) {
        let interval = i64::from(self.config.food_regrowth_interval);
        let jitter = i64::from(self.config.food_regrowth_jitter);
        let offset = if jitter > 0 {
            self.plant_rng.random_range(-jitter..=jitter)
        } else {
            0
        };
        let due = self
            .turn
            .saturating_add(1)
            .saturating_add((interval + offset).max(1) as u64);
        self.food_regrowth_schedule
            .entry(due)
            .or_default()
            .push(position);
    }

    pub(crate) fn spawn_corpse(
        &mut self,
        position: Vec3,
        energy: f32,
        body_color: RgbColor,
    ) -> Option<FoodState> {
        let retained = energy * CORPSE_ENERGY_RETENTION;
        (retained > 0.0).then(|| self.spawn_food(position, retained, Some(body_color)))
    }

    fn spawn_food(&mut self, position: Vec3, energy: f32, corpse: Option<RgbColor>) -> FoodState {
        let (kind, color) = match corpse {
            Some(body_color) => (FoodKind::Corpse, body_color),
            None => {
                const JITTER: f32 = 0.15;
                let mut jitter = |c: f32| c + self.plant_rng.random_range(-JITTER..=JITTER);
                let color = RgbColor {
                    r: jitter(PLANT_COLOR.r),
                    g: jitter(PLANT_COLOR.g),
                    b: jitter(PLANT_COLOR.b),
                };
                (FoodKind::Plant, color.clamped())
            }
        };
        let food = FoodState {
            id: FoodId(self.next_food_id),
            position,
            energy,
            kind,
            color,
        };
        self.next_food_id += 1;
        self.space.insert(Body::food(&food));
        self.foods.push(food.clone());
        food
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
