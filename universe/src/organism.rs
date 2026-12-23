use crate::parts::{
    self, bounded, ActionType, Brain as _, Choice, Constants, Drives, FoodKind, Genome as _, Hit,
    Life, Limits, MotorCommand, MouthAction, Senses,
};
#[cfg(feature = "profiling")]
use crate::profiling;
use crate::sensing::{energy_signal, health_signal, look, VisionScratch};
use crate::{Brain, Genome, OrganismState, Settings};
use kernel::Space;
use serde::{Deserialize, Serialize};
#[cfg(feature = "profiling")]
use std::time::Instant;

const MIN_VISION_DISTANCE: u32 = 1;
const MAX_VISION_DISTANCE: u32 = 10;
const INTERACTION_REACH: f32 = 1.45;
const BODY_MASS_METABOLIC_EXPONENT: f32 = 0.75;
const HOMEOSTATIC_THRESHOLD: f32 = 5.0;
const ATTACK_DAMAGE_FRACTION: f32 = 0.5;
const HEALTH_REGEN_FRACTION: f32 = 0.10;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OrganismSettings {
    pub interaction_fov_deg: f32,
    pub vision_distance: u32,
    pub passive_metabolism_cost_per_unit: f32,
    pub body_mass_metabolic_cost_coeff: f32,
    pub motor_energy_cost: f32,
    pub force_random_actions: bool,
    pub consume_on_kill: bool,
}

impl Default for OrganismSettings {
    fn default() -> Self {
        Self {
            interaction_fov_deg: 90.0,
            vision_distance: 5,
            passive_metabolism_cost_per_unit: 0.004,
            body_mass_metabolic_cost_coeff: 1.0,
            motor_energy_cost: 0.4,
            force_random_actions: false,
            consume_on_kill: true,
        }
    }
}

impl Constants for OrganismSettings {
    fn validate(&self) -> Result<(), String> {
        if !(self.interaction_fov_deg > 0.0 && self.interaction_fov_deg <= 180.0) {
            return Err("interaction_fov_deg must be positive and at most 180 degrees".into());
        }
        if !(MIN_VISION_DISTANCE..=MAX_VISION_DISTANCE).contains(&self.vision_distance) {
            return Err(format!(
                "vision_distance must be in [{MIN_VISION_DISTANCE}, {MAX_VISION_DISTANCE}]"
            ));
        }
        for (name, value) in [
            (
                "passive_metabolism_cost_per_unit",
                self.passive_metabolism_cost_per_unit,
            ),
            (
                "body_mass_metabolic_cost_coeff",
                self.body_mass_metabolic_cost_coeff,
            ),
            ("motor_energy_cost", self.motor_energy_cost),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(format!("{name} must be finite and >= 0"));
            }
        }
        Ok(())
    }
}

#[derive(Default)]
pub struct Scratch {
    brain: <Brain as parts::Brain>::Scratch,
    vision: VisionScratch,
}

impl parts::Organism for OrganismState {
    type Settings = OrganismSettings;
    type Scratch = Scratch;

    fn develop(genome: &Genome, settings: &OrganismSettings) -> Life {
        let mut life = Life::new(genome, Brain::grow(genome));
        refresh_base_metabolic_cost(&mut life, settings.body_mass_metabolic_cost_coeff);
        life
    }

    fn upkeep(&self, settings: &OrganismSettings) -> f32 {
        let factor = if self.energy >= HOMEOSTATIC_THRESHOLD {
            1.0
        } else {
            0.5 + 0.5 * (self.energy.max(0.0) / HOMEOSTATIC_THRESHOLD)
        };
        settings.passive_metabolism_cost_per_unit * self.life.base_metabolic_cost * factor
    }

    fn decide(
        &mut self,
        space: &Space,
        settings: &Settings,
        scratch: &mut Scratch,
        key: u64,
    ) -> Choice {
        let range = settings.organism.vision_distance as f32;
        let food_in_range = look(self, space, range, &mut scratch.vision);
        self.life.sight.clone_from(&scratch.vision.sight);
        let drives = if settings.organism.force_random_actions {
            random_drives(key)
        } else {
            let senses = Senses {
                energy: energy_signal(self),
                health: health_signal(self),
                sight: &scratch.vision.sight,
            };
            let brain = &mut self.life.brain;
            let drives = brain.think(&senses, &mut scratch.brain);
            #[cfg(feature = "profiling")]
            let started = Instant::now();
            let age = self.age_turns.saturating_add(1);
            brain.learn(&self.genome, age, &settings.brain, &mut scratch.brain);
            #[cfg(feature = "profiling")]
            profiling::record_brain_plasticity_total(started.elapsed());
            drives
        };
        self.life.drives = drives;
        let [thrust, yaw, pitch, mouth, _] = drives;
        Choice {
            command: MotorCommand {
                thrust,
                yaw,
                pitch,
                mouth: (motor_sample(key, 1) < mouth.abs()).then_some(if mouth > 0.0 {
                    MouthAction::Eat
                } else {
                    MouthAction::Attack
                }),
                reproduce: false,
            },
            food_in_range,
        }
    }

    fn rest(&mut self) {
        let life = &mut self.life;
        if life.health < life.max_health {
            let rest = (1.0 - life.last_motors.effort()).max(0.0);
            let regeneration = (life.max_health.max(1.0) * HEALTH_REGEN_FRACTION).max(0.0);
            life.health = (life.health + rest * regeneration).min(life.max_health);
        }
    }

    fn eat(&mut self, kind: FoodKind, energy: f32) {
        self.energy += energy;
        match kind {
            FoodKind::Plant => self.life.plant_consumptions_count += 1,
            FoodKind::Corpse => self.life.prey_consumptions_count += 1,
        }
    }

    fn hit(&mut self, strength: f32, luck: f32) -> Hit {
        let life = &mut self.life;
        if luck >= (strength / life.max_health.max(1.0)).min(1.0) {
            return Hit::Missed;
        }
        let damage = (strength * ATTACK_DAMAGE_FRACTION).min(life.health);
        life.health -= damage;
        life.damage_taken_last_turn += damage;
        if life.health > 0.0 {
            Hit::Wounded
        } else {
            Hit::Killed
        }
    }

    fn valid(&self, settings: &Settings) -> bool {
        let life = &self.life;
        life.max_health.is_finite()
            && life.base_metabolic_cost.is_finite()
            && life.health > 0.0
            && life.health <= life.max_health
            && life.drives.iter().all(|drive| drive.abs() <= 1.0)
            && life.sight.iter().all(|light| light.is_finite())
            && (life.sight.is_empty() || life.sight.len() == self.genome.receptors().len())
            && self.genome.valid()
            && life.brain.valid(&self.genome, &settings.brain)
    }

    fn limits(settings: &OrganismSettings) -> Limits {
        Limits {
            sight: settings.vision_distance as f32,
            reach: INTERACTION_REACH,
            half_angle_deg: settings.interaction_fov_deg * 0.5,
            motor_energy_cost: settings.motor_energy_cost,
        }
    }
}

pub(crate) fn refresh_base_metabolic_cost(life: &mut Life, coeff: f32) {
    let mass = if coeff <= 0.0 {
        0.0
    } else {
        coeff * life.max_health.max(0.0).powf(BODY_MASS_METABOLIC_EXPONENT)
    };
    life.base_metabolic_cost = life.brain.upkeep() + mass;
}

fn random_drives(key: u64) -> Drives {
    bounded(std::array::from_fn(|i| {
        let u = motor_sample(key, 3 + i as u64);
        match ActionType::ALL[i] {
            ActionType::Thrust | ActionType::Reproduce => u,
            _ => 2.0 * u - 1.0,
        }
    }))
}

pub(crate) fn motor_sample(key: u64, channel: u64) -> f32 {
    let bits = mix_u64(key ^ channel.wrapping_mul(0x9E37_79B1_85EB_CA87)) >> 40;
    bits as f32 / (1_u32 << 24) as f32
}

pub(crate) fn mix_u64(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^= value >> 31;
    value
}
