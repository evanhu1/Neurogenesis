use super::world::Noise;
use super::*;
use config::food_ecology_policy;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use types::FOOD_RADIUS;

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
        for _ in 0..self.config.world_width.pow(3) {
            let position = sample_position(&mut sites, width);
            let sample = jitter.random::<f32>();
            let value = fertility.at(position) * (0.5 + sample) * sample.powf(exponent);
            if value >= self.config.food_fertility_threshold
                && !self.space.blocked(position, FOOD_RADIUS)
            {
                self.spawn_food(position, self.config.food_energy, FoodKind::Plant);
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
                    spawned.push(self.spawn_food(
                        position,
                        self.config.food_energy,
                        FoodKind::Plant,
                    ));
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
            self.rng.random_range(-jitter..=jitter)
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

    pub(crate) fn spawn_corpse(&mut self, position: Vec3, energy: f32) -> Option<FoodState> {
        let retained = energy * CORPSE_ENERGY_RETENTION;
        (retained > 0.0).then(|| self.spawn_food(position, retained, FoodKind::Corpse))
    }

    fn spawn_food(&mut self, position: Vec3, energy: f32, kind: FoodKind) -> FoodState {
        let mut visual = types::food_visual(kind);
        if kind == FoodKind::Plant {
            visual =
                crate::jitter_visual_rgb_uniform(visual, &mut self.rng, crate::PLANT_COLOR_JITTER);
        }
        let food = FoodState {
            id: FoodId(self.next_food_id),
            position,
            energy,
            kind,
            visual,
        };
        self.next_food_id += 1;
        self.space.insert(Body::food(&food));
        self.foods.push(food.clone());
        food
    }
}
