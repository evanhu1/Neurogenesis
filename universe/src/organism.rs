use crate::genome::MIN_BODY_MASS;
use crate::parts::{
    self, bounded, turn, ActionType, Brain as _, Choice, Constants, Drives, FoodKind, Genome as _,
    Life, LifecycleGenes, Limits, MotorCommand, MouthAction, Presence, Reproduction as _,
    Surroundings, Thing, REFERENCE_MASS,
};
#[cfg(feature = "profiling")]
use crate::profiling;
use crate::sensing::{sense, Traces};
use crate::{Brain, Genome, OrganismState, Reproduction, Settings};
use kernel::{RgbColor, Vec3, Vec4};
use serde::{Deserialize, Serialize};
#[cfg(feature = "profiling")]
use std::time::Instant;

const INTERACTION_REACH: f32 = 1.8;
const BODY_MASS_METABOLIC_EXPONENT: f32 = 0.75;
const HOMEOSTATIC_THRESHOLD: f32 = 5.0;
const MOUTHFUL: f32 = 40.0;
const PLANT_DIGESTION: f32 = 10.0;
const FLESH_DIGESTION: f32 = 14.0;
const STANDING: f32 = 0.2;
const HEALTH_REGEN_FRACTION: f32 = 0.10;
const STEERING_GAIN: f32 = 8.0;
const STILL_WAKE: f32 = 0.1;
pub(crate) const GAPE: f32 = 0.7;
const EVASION: f32 = 10.0;
const LEAP: f32 = 2.0;
const EXERTION: f32 = 0.15;
const BREATH: f32 = 0.05;
const TIRED: f32 = 0.4;
const SUNBURN: f32 = 1.0;
const SHADE: f32 = 0.3;
const FLAVOR: f32 = 0.5;
const FUSSINESS: f32 = 3.0;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OrganismSettings {
    pub interaction_fov_deg: f32,
    pub passive_metabolism_cost_per_unit: f32,
    pub body_mass_metabolic_cost_coeff: f32,
    pub motor_energy_cost: f32,
    pub force_random_actions: bool,
}

impl Default for OrganismSettings {
    fn default() -> Self {
        Self {
            interaction_fov_deg: 90.0,
            passive_metabolism_cost_per_unit: 0.0120,
            body_mass_metabolic_cost_coeff: 1.0,
            motor_energy_cost: 3.0,
            force_random_actions: false,
        }
    }
}

impl Constants for OrganismSettings {
    fn validate(&self) -> Result<(), String> {
        if !(self.interaction_fov_deg > 0.0 && self.interaction_fov_deg <= 180.0) {
            return Err("interaction_fov_deg must be positive and at most 180 degrees".into());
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
        around: &Surroundings,
        traces: &Traces,
        settings: &Settings,
        scratch: &mut Scratch,
        key: u64,
    ) -> Choice {
        let (senses, smells) = sense(self, around, traces);
        self.life.smells = smells;
        let drives = if settings.organism.force_random_actions {
            random_drives(key)
        } else {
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
        let [thrust, yaw, pitch, mouth, ..] = drives;
        let (mut yaw, mut pitch, mut total) = (yaw, pitch, 0.0);
        for (want, smell) in drives[ActionType::MOTORS..].iter().zip(&smells) {
            total += want.abs() * smell.pull();
        }
        for (want, smell) in drives[ActionType::MOTORS..].iter().zip(&smells) {
            let gain =
                STEERING_GAIN * want * want.abs() * smell.pull() / f32::max(total, f32::EPSILON);
            yaw += gain * smell.right;
            pitch += gain * smell.up;
        }
        let [yaw, pitch] = turn(yaw, pitch);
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
            food_in_reach: matches!(around.touched(traces), Some(Thing::Food(_))),
        }
    }

    fn presence(&self) -> Presence {
        let genes = self.genome.body();
        let mass = genes.body_mass as f32;
        let stir = STILL_WAKE + self.life.last_motors.thrust.powi(2);
        Presence {
            position: self.position,
            reach: INTERACTION_REACH * self.life.length,
            mass,
            grazing: genes.digests(FoodKind::Plant),
            appetite: genes.digests(FoodKind::Corpse),
            scent: blend(genes),
            wake: stir * mass / REFERENCE_MASS,
            blood: self.life.max_health - self.life.health,
            heading: self.facing.forward(),
            sociable: self.life.drives[ActionType::WantKin.index()] > 0.0,
            call: if Reproduction::ripe(self) {
                self.life.drives[ActionType::Reproduce.index()]
            } else {
                0.0
            },
        }
    }

    fn swim(&mut self, thrust: f32) -> f32 {
        let vigor = vigor(self);
        let breath = self.life.stamina + BREATH - EXERTION * thrust.powi(3);
        self.life.stamina = breath.clamp(0.0, 1.0);
        let length = self.life.length;
        vigor * (thrust * length.min(1.0) + leap(length) * thrust.powi(8))
    }

    fn rest(&mut self) {
        let life = &mut self.life;
        if life.health < life.max_health {
            let rest = (1.0 - life.last_motors.effort()).max(0.0);
            let regrown = rest * HEALTH_REGEN_FRACTION * life.max_health;
            let regrown = regrown.min(life.max_health - life.health);
            life.health += regrown;
            self.energy -= regrown;
        }
    }

    fn digest(&mut self) {
        let genes = self.genome.body();
        let rate = PLANT_DIGESTION * genes.digests(FoodKind::Plant)
            + FLESH_DIGESTION * genes.digests(FoodKind::Corpse);
        let digested = (rate * self.life.length.powi(2)).min(self.life.gut);
        self.life.gut -= digested;
        self.energy += digested;
    }

    fn burn(&mut self, light: f32) {
        let glare = (light - SHADE).max(0.0);
        self.hit(SUNBURN * glare * glare * self.life.max_health);
    }

    fn eat(&mut self, kind: FoodKind, scent: RgbColor, energy: f32) {
        self.life.gut += energy * gains(self.genome.body(), kind, scent);
        match kind {
            FoodKind::Plant => self.life.plant_consumptions_count += 1,
            FoodKind::Corpse => self.life.prey_consumptions_count += 1,
        }
    }

    fn mouthful(&self) -> f32 {
        let gape = MOUTHFUL * self.life.length.powi(2);
        let slowness = 1.0 - self.life.last_motors.thrust;
        (gape * slowness).min(self.room())
    }

    fn room(&self) -> f32 {
        (self.life.max_health - self.life.gut).max(0.0)
    }

    fn lunge(&self) -> f32 {
        (STANDING + (1.0 - STANDING) * self.life.last_motors.thrust * vigor(self)).powi(2)
    }

    fn dodge(&self) -> f32 {
        EVASION * (self.life.last_motors.thrust * vigor(self)).powi(6)
    }

    fn bite(&self) -> f32 {
        GAPE * self.life.max_health
    }

    fn hit(&mut self, bite: f32) -> f32 {
        let life = &mut self.life;
        let torn = bite.min(life.health);
        life.health -= torn;
        life.damage_taken_last_turn += torn;
        torn
    }

    fn flesh(&self) -> f32 {
        self.life.health + self.energy.max(0.0)
    }

    fn valid(&self, settings: &Settings) -> bool {
        let life = &self.life;
        life.max_health.is_finite()
            && life.base_metabolic_cost.is_finite()
            && life.health > 0.0
            && life.health <= life.max_health
            && life.gut >= 0.0
            && life.drives.iter().all(|drive| drive.abs() <= 1.0)
            && self.genome.valid()
            && life.brain.valid(&self.genome, &settings.brain)
    }

    fn limits(settings: &OrganismSettings) -> Limits {
        Limits {
            reach: INTERACTION_REACH,
            half_angle_deg: settings.interaction_fov_deg * 0.5,
            motor_energy_cost: settings.motor_energy_cost,
        }
    }
}

fn leap(length: f32) -> f32 {
    LEAP * (length.powi(-2) - 1.0).max(0.0)
}

pub(crate) fn top_speed() -> f32 {
    1.0 + leap((MIN_BODY_MASS as f32 / REFERENCE_MASS).cbrt())
}

fn vigor(o: &OrganismState) -> f32 {
    TIRED + (1.0 - TIRED) * o.life.stamina
}

pub(crate) fn grip(relative_mass: f32) -> f32 {
    1.0 / (1.0 + (relative_mass / GAPE).powi(4))
}

pub(crate) fn blend(genes: &LifecycleGenes) -> Vec4 {
    odors(genes.scent).extend(FLAVOR * genes.digests(FoodKind::Corpse))
}

pub(crate) fn odors(scent: RgbColor) -> Vec3 {
    let odors = Vec3::new(scent.r, scent.g, scent.b) + f32::EPSILON;
    odors / odors.element_sum()
}

pub(crate) fn gains(genes: &LifecycleGenes, kind: FoodKind, scent: RgbColor) -> f32 {
    let suits = match kind {
        FoodKind::Plant => {
            let apart = (odors(genes.scent) - odors(scent)).abs().element_sum();
            suits(Vec4::splat(apart)).x
        }
        FoodKind::Corpse => 1.0,
    };
    genes.digests(kind) * suits
}

#[inline(always)]
pub(crate) fn suits(apart: Vec4) -> Vec4 {
    let misfit = FUSSINESS * apart;
    Vec4::ONE / (Vec4::ONE + misfit * misfit)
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
