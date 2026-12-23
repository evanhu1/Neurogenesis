use crate::organism::{blend, grip};
use crate::parts::{
    lure, ActionType, FoodKind, Genome as _, Presence, Senses, SensoryReceptor, Signal, Smell,
    Smells, Surroundings,
};
use crate::vicinity::{Sensor, Trace};
use crate::OrganismState;
use kernel::{vectorized, EntityId, Vec3, Vec4};

const RANGE: f32 = 9.0;
const STRONG_SCENT: f32 = 30.0;
const STRONG_WAKE: f32 = 0.05;
const STRANGENESS: f32 = 4.0;
const ELBOW_ROOM: f32 = 3.0;
const COHESION: f32 = 0.5;

pub(crate) fn sense(
    o: &OrganismState,
    around: &Surroundings,
    touched: Option<EntityId>,
) -> (Senses, Smells) {
    #[cfg(feature = "profiling")]
    let started = std::time::Instant::now();
    let mut smells = Smells::default();
    let inward = o.facing.0.inverse();
    let (forage, prey, flock, threat) = trace(o, around);
    let mut smell = |signal: Signal, total: f32, strength: f32, way: Vec3| {
        let pull = inward * way * saturate(strength);
        smells[signal as usize] = Smell {
            level: saturate(total),
            ahead: pull.x,
            right: pull.z,
            up: pull.y,
        };
    };
    let (still, moving) = (forage.strongest(), prey.strongest());
    let food = if moving.0 > still.0 { moving } else { still };
    let (strength, source) = food;
    let amount = forage.total() + prey.total();
    smell(Signal::Food, amount, strength, source.normalize_or_zero());
    let sociable = o.life.drives[ActionType::WantKin.index()] > 0.0;
    let (strength, way) = flock.company(sociable);
    smell(Signal::Kin, flock.nearest.total(), strength, way);
    let (strength, source) = threat.strongest();
    smell(
        Signal::Threat,
        threat.total(),
        strength,
        source.normalize_or_zero(),
    );
    let light = around.sunlight.at(o.position);
    let shy = o.life.drives[ActionType::WantLight.index()] < 0.0;
    let glare = if shy { light } else { 1.0 - light };
    let sky = inward * Vec3::Y * glare;
    smells[Signal::Light as usize] = Smell {
        level: light,
        ahead: sky.x,
        right: sky.z,
        up: sky.y,
    };
    let mut senses = Senses::default();
    for (sense, smell) in senses.iter_mut().zip(&smells) {
        *sense = smell.level;
    }
    let mut feel = |receptor: SensoryReceptor, value| senses[receptor as usize] = value;
    let (signal, want) = lure(&o.life.drives, &smells);
    feel(
        SensoryReceptor::Course,
        want * smells[signal as usize].ahead,
    );
    feel(SensoryReceptor::Energy, energy_signal(o));
    feel(
        SensoryReceptor::Fullness,
        o.life.gut / o.life.max_health.max(1.0),
    );
    feel(SensoryReceptor::Health, health_signal(o));
    feel(SensoryReceptor::Pain, pain_signal(o));
    let genes = o.genome.body();
    match touched {
        Some(EntityId::Item(id)) => {
            let kind = around.food(id).expect("touched food is there").kind;
            feel(SensoryReceptor::Taste, genes.digests(kind));
        }
        Some(EntityId::Organism(id)) => {
            let other = around.body(id).expect("touched body is alive");
            let mass = genes.body_mass as f32;
            let likeness = likeness(blend(genes.scent), other.scent);
            let appetite = genes.digests(FoodKind::Corpse) * (1.0 - likeness);
            feel(SensoryReceptor::Taste, -appetite);
            feel(SensoryReceptor::Likeness, likeness);
            feel(
                SensoryReceptor::Size,
                (other.mass - mass) / (other.mass + mass),
            );
        }
        None => {}
    }
    #[cfg(feature = "profiling")]
    crate::profiling::record_brain_stage(crate::profiling::BrainStage::Sensing, started.elapsed());
    (senses, smells)
}

struct Nose {
    plankton: f32,
    flesh: f32,
    food: Trace,
}

impl Sensor<{ FoodKind::COUNT }> for Nose {
    #[inline(always)]
    fn feel(&mut self, offset: [Vec4; 3], near: Vec4, [plants, corpses]: [Vec4; 2]) {
        let scent = self.plankton * plants + self.flesh * corpses;
        self.food.add(scent * near, offset);
    }
}

struct Whiskers {
    scent: Vec3,
    mass: f32,
    appetite: f32,
    prey: Trace,
    flock: Flock,
    threat: Trace,
}

#[derive(Default)]
struct Flock {
    nearest: Trace,
    center: [Vec4; 3],
    course: [Vec4; 3],
}

impl Flock {
    #[inline(always)]
    fn add(&mut self, strength: Vec4, offset: [Vec4; 3], heading: [Vec4; 3]) {
        self.nearest.add(strength, offset);
        for axis in 0..3 {
            self.center[axis] += strength * offset[axis];
            self.course[axis] += strength * heading[axis];
        }
    }

    fn company(&self, sociable: bool) -> (f32, Vec3) {
        let (strength, nearest) = self.nearest.strongest();
        let (toward, distance) = nearest.normalize_and_length();
        if !sociable || strength <= 0.0 {
            return (strength, toward);
        }
        let sum = |axes: [Vec4; 3]| Vec3::from_array(axes.map(Vec4::element_sum));
        let center = sum(self.center).normalize_or_zero();
        let course = sum(self.course) / self.nearest.total();
        let apart = (1.0 - distance / ELBOW_ROOM).max(0.0);
        let together = COHESION * center + (1.0 - COHESION) * course;
        (strength, (1.0 - apart) * together - apart * toward)
    }
}

impl Sensor<{ Presence::TRAITS }> for Whiskers {
    #[inline(always)]
    fn feel(&mut self, offset: [Vec4; 3], near: Vec4, body: [Vec4; Presence::TRAITS]) {
        let [mass, appetite, red, green, blue, wake, blood, x, y, z] = body;
        let heading = [x, y, z];
        let Vec3 { x, y, z } = self.scent;
        let differences = (red - x).abs() + (green - y).abs() + (blue - z).abs();
        let kin = (Vec4::ONE - STRANGENESS * differences).max(Vec4::ZERO);
        let strange = Vec4::ONE - kin;
        let wake = wake * near / STRONG_WAKE;
        let flesh = grip(mass / self.mass) * wake + blood * near / STRONG_SCENT;
        self.prey.add(strange * flesh * self.appetite, offset);
        self.flock.add(kin * wake, offset, heading);
        let danger = appetite * grip(self.mass / mass);
        let looming = facing_us(offset, heading);
        self.threat.add(strange * danger * looming * wake, offset);
    }
}

#[inline(always)]
fn facing_us(offset: [Vec4; 3], heading: [Vec4; 3]) -> Vec4 {
    let dot = |a: [Vec4; 3], b: [Vec4; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let toward = (-dot(offset, heading)).max(Vec4::ZERO);
    let aim = toward * toward / dot(offset, offset).max(Vec4::splat(f32::EPSILON));
    aim * aim
}

vectorized! {
    fn trace(o: &OrganismState, around: &Surroundings) -> (Trace, Trace, Flock, Trace) {
        let genes = o.genome.body();
        let mut nose = Nose {
            plankton: genes.digests(FoodKind::Plant) / STRONG_SCENT,
            flesh: genes.digests(FoodKind::Corpse) / STRONG_SCENT,
            food: Trace::default(),
        };
        around.near_foods.near(o.position, RANGE, &mut nose);
        let mut whiskers = Whiskers {
            scent: blend(genes.scent),
            mass: genes.body_mass as f32,
            appetite: genes.digests(FoodKind::Corpse),
            prey: Trace::default(),
            flock: Flock::default(),
            threat: Trace::default(),
        };
        around.near_bodies.near(o.position, RANGE, &mut whiskers);
        (nose.food, whiskers.prey, whiskers.flock, whiskers.threat)
    }
}

fn saturate(strength: f32) -> f32 {
    strength / (strength + 1.0)
}

pub(crate) fn likeness(a: Vec3, b: Vec3) -> f32 {
    let differences = (a.x - b.x).abs() + (a.y - b.y).abs() + (a.z - b.z).abs();
    (1.0 - STRANGENESS * differences).max(0.0)
}

pub(crate) fn energy_signal(o: &OrganismState) -> f32 {
    let energy = o.energy.max(0.0);
    energy / (energy + o.life.max_health.max(1.0))
}

pub(crate) fn health_signal(o: &OrganismState) -> f32 {
    (o.life.health / o.life.max_health.max(1.0)).clamp(0.0, 1.0)
}

fn pain_signal(o: &OrganismState) -> f32 {
    (o.life.damage_taken_last_turn / o.life.max_health.max(1.0)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::support::make_single_action_organism;
    use kernel::{Orientation, Quat};

    #[test]
    fn health_and_energy_signals_are_bounded() {
        let facing = Orientation(Quat::IDENTITY);
        let mut organism = make_single_action_organism(1, Vec3::ONE, facing, None, 0.0, 300.0);
        organism.life.health = 25.0;
        organism.life.max_health = 100.0;
        organism.energy = 100.0;

        assert_eq!(health_signal(&organism), 0.25);
        assert_eq!(energy_signal(&organism), 0.5);

        organism.life.health = 150.0;
        organism.energy = -5.0;
        assert_eq!(health_signal(&organism), 1.0);
        assert_eq!(energy_signal(&organism), 0.0);
    }
}
