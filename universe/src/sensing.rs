use crate::organism::{blend, gains, odors, suits, GAPE};
use crate::parts::{
    lure, shortest, ActionType, Food, FoodKind, Genome as _, Limits, Presence, Senses,
    SensoryReceptor, Signal, Smell, Smells, Surroundings, Thing,
};
use crate::vicinity::{Near, Sensor, Trace, Tracer, Vicinity};
use crate::OrganismState;
use kernel::{vectorized, Vec3, Vec4};
use rayon::prelude::*;
use std::iter::chain;

const RANGE: f32 = 9.0;
const CALL_RANGE: f32 = 25.0;
const PLUME: f32 = 0.1;
const PLUME_REACH: f32 = 25.0;
const VENT_PLUME: f32 = 0.01;
const STRONG_SCENT: f32 = 30.0;
const STRONG_WAKE: f32 = 0.05;
const STRANGENESS: f32 = 4.0;
const ELBOW_ROOM: f32 = 3.0;
const COHESION: f32 = 0.5;
const BODIES_PER_TASK: usize = 16;
const TRAITS: usize = 14;
const CALL_TRAITS: usize = 5;

pub(crate) fn sense(o: &OrganismState, around: &Surroundings, traces: &Traces) -> (Senses, Smells) {
    #[cfg(feature = "profiling")]
    let started = std::time::Instant::now();
    let mut smells = Smells::default();
    let inward = o.facing.0.inverse();
    let Traces {
        forage,
        prey,
        mate,
        kin,
        company,
        threat,
        ..
    } = traces;
    let mut smell = |signal: Signal, total: f32, strength: f32, way: Vec3| {
        let pull = inward * way * saturate(strength);
        smells[signal as usize] = Smell {
            level: saturate(total),
            ahead: pull.x,
            right: pull.z,
            up: pull.y,
        };
    };
    let mut food = if prey.strongest > forage.strongest {
        *prey
    } else {
        *forage
    };
    let genes = o.genome.body();
    let blooms = around.blooms.iter().map(|bloom| (bloom, PLUME));
    let vents = around.vents.iter().map(|vent| (vent, VENT_PLUME));
    for (patch, plume) in blooms.chain(vents) {
        let source = shortest(patch.place - o.position, around.width);
        let grazing = gains(genes, FoodKind::Plant, patch.scent);
        let interest = grazing.max(genes.digests(FoodKind::Corpse));
        let strongest = interest * plume * (-source.length() / PLUME_REACH).exp();
        if strongest > food.strongest {
            food.source = source;
            food.strongest = strongest;
        }
    }
    smell(
        Signal::Food,
        forage.total + prey.total,
        food.strongest,
        food.source.normalize_or_zero(),
    );
    smell(
        Signal::Mate,
        mate.total,
        mate.strongest,
        mate.source.normalize_or_zero(),
    );
    smell(Signal::Kin, kin.total, kin.strongest, *company);
    smell(
        Signal::Threat,
        threat.total,
        threat.strongest,
        threat.source.normalize_or_zero(),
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
    match around.touched(traces) {
        Some(Thing::Food(food)) => {
            feel(SensoryReceptor::Taste, gains(genes, food.kind, food.color));
        }
        Some(Thing::Body(other)) => {
            let mass = genes.body_mass as f32;
            let likeness = likeness(blend(genes), other.scent);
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

#[derive(Debug, Clone, Copy, Default)]
pub struct Traces {
    forage: Trace,
    prey: Trace,
    mate: Trace,
    kin: Trace,
    company: Vec3,
    threat: Trace,
    nearest: f32,
    pub touched: Option<u32>,
}

impl Traces {
    pub fn alone_within(&self, distance: f32) -> bool {
        self.nearest > distance * distance
    }
}

#[derive(Debug, Default)]
pub(crate) struct Nerves {
    vicinity: Vicinity<TRAITS>,
    callers: Vicinity<CALL_TRAITS>,
    traces: Vec<Traces>,
}

impl Nerves {
    pub fn traces(&self) -> &[Traces] {
        &self.traces
    }

    pub fn trace(
        &mut self,
        width: f32,
        bodies: &[Presence],
        foods: &[Food],
        limits: &Limits,
    ) -> &[Traces] {
        let bodies_here = bodies.iter().map(|body| (body.position, traits(body)));
        let foods_here = foods.iter().map(|food| (food.position, scents(food)));
        self.vicinity
            .chart(width, RANGE, bodies.len() + foods.len(), || {
                chain(bodies_here.clone(), foods_here.clone())
            });
        let calls = bodies.iter().filter(|body| body.call > 0.0).map(|body| {
            let [red, green, blue, flavor] = body.scent.to_array();
            (body.position, [red, green, blue, flavor, body.call])
        });
        self.callers
            .chart(width, CALL_RANGE, calls.clone().count(), || calls.clone());
        let (vicinity, callers, aim) = (&self.vicinity, &self.callers, limits.cos_squared());
        bodies
            .par_iter()
            .with_min_len(BODIES_PER_TASK)
            .map(|body| Traces {
                mate: hear(body, callers),
                ..trace(body, vicinity, aim)
            })
            .collect_into_vec(&mut self.traces);
        &self.traces
    }
}

fn traits(body: &Presence) -> [f32; TRAITS] {
    let [red, green, blue, flavor] = body.scent.to_array();
    let [x, y, z] = body.heading.to_array();
    let lightness = 1.0 / body.mass;
    [
        body.mass,
        lightness,
        body.appetite,
        red,
        green,
        blue,
        flavor,
        body.wake,
        body.blood,
        x,
        y,
        z,
        0.0,
        0.0,
    ]
}

fn scents(food: &Food) -> [f32; TRAITS] {
    let mut scents = [0.0; TRAITS];
    let kind = match food.kind {
        FoodKind::Plant => TRAITS - 2,
        FoodKind::Corpse => TRAITS - 1,
    };
    scents[kind] = food.energy;
    scents[3..6].copy_from_slice(&odors(food.color).to_array());
    scents
}

#[inline(always)]
fn dot(a: [Vec4; 3], b: [Vec4; 3]) -> Vec4 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
fn fade(d2: Vec4) -> Vec4 {
    const SHRINK: f32 = 1.0 / (RANGE * RANGE);
    let near = (Vec4::ONE - d2 * SHRINK).max(Vec4::ZERO);
    near * near
}

struct Feelers<'a> {
    me: &'a Presence,
    aim: f32,
    lightness: f32,
    forage: Tracer,
    prey: Tracer,
    threat: Tracer,
    kin: Tracer,
    center: [Vec4; 3],
    course: [Vec4; 3],
    nearest: Vec4,
    touched: Option<(f32, u32)>,
}

impl Sensor<TRAITS> for Feelers<'_> {
    #[inline(always)]
    fn feel(&mut self, near: Near<TRAITS>) {
        const LOUDNESS: f32 = 1.0 / STRONG_WAKE;
        const RICHNESS: f32 = 1.0 / STRONG_SCENT;
        let Near { offset, d2, .. } = near;
        let [mass, lightness, appetite, red, green, blue, flavor, wake, blood, x, y, z, plants, corpses] =
            near.traits;
        let (me, heading) = (self.me, [x, y, z]);
        let kin = affinity([red, green, blue, flavor], me.scent);
        let strange = Vec4::ONE - kin;
        let edible = strain(mass * self.lightness);
        let deadly = strain(lightness * me.mass);
        let [edible, deadly, thin, close] = inverses([edible, deadly, Vec4::ONE + d2, d2]);
        let faded = fade(d2) * thin;
        let wake = wake * faded * LOUDNESS;
        let suits = suits(differences([red, green, blue], me.scent));
        let forage = me.grazing * suits * plants + me.appetite * corpses;
        self.forage.add(forage * faded * RICHNESS, offset);
        let flesh = edible * wake + blood * faded * RICHNESS;
        self.prey.add(strange * flesh * me.appetite, offset);
        let toward = (-dot(offset, heading)).max(Vec4::ZERO);
        let aim = toward * toward * close;
        self.threat
            .add(strange * appetite * deadly * aim * aim * wake, offset);
        let company = kin * wake;
        self.kin.add(company, offset);
        if me.sociable {
            for axis in 0..3 {
                self.center[axis] += company * offset[axis];
                self.course[axis] += company * heading[axis];
            }
        }
        self.nearest = self.nearest.min(d2);
        let ahead = offset[0] * me.heading.x + offset[1] * me.heading.y + offset[2] * me.heading.z;
        let facing = ahead.cmpgt(Vec4::ZERO) & (ahead * ahead).cmpge(self.aim * d2);
        let mut reached = (facing & d2.cmple(Vec4::splat(me.reach * me.reach))).bitmask();
        while reached != 0 {
            let lane = reached.trailing_zeros() as usize;
            reached &= reached - 1;
            if self.touched.is_none_or(|(best, _)| d2[lane] < best) {
                self.touched = Some((d2[lane], near.index[lane]));
            }
        }
    }
}

#[inline(always)]
fn strain(relative_mass: Vec4) -> Vec4 {
    let squared = relative_mass * relative_mass * (1.0 / (GAPE * GAPE));
    Vec4::ONE + squared * squared
}

#[inline(always)]
fn inverses([a, b, c, d]: [Vec4; 4]) -> [Vec4; 4] {
    let (ab, cd) = (a * b, c * d);
    let inverse = Vec4::ONE / (ab * cd);
    let (ab, cd) = (inverse * cd, inverse * ab);
    [ab * b, ab * a, cd * d, cd * c]
}

vectorized! {
    fn trace(me: &Presence, vicinity: &Vicinity<TRAITS>, aim: f32) -> Traces {
        let mut feelers = Feelers {
            me,
            aim,
            lightness: 1.0 / me.mass,
            forage: Tracer::default(),
            prey: Tracer::default(),
            threat: Tracer::default(),
            kin: Tracer::default(),
            center: Default::default(),
            course: Default::default(),
            nearest: Vec4::splat(RANGE * RANGE),
            touched: None,
        };
        vicinity.feel(me.position, RANGE, &mut feelers);
        feelers.traces()
    }
}

struct Ears {
    scent: Vec4,
    mate: Tracer,
}

impl Sensor<CALL_TRAITS> for Ears {
    #[inline(always)]
    fn feel(&mut self, near: Near<CALL_TRAITS>) {
        const SHRINK: f32 = 1.0 / (CALL_RANGE * CALL_RANGE);
        let [red, green, blue, flavor, call] = near.traits;
        let kin = affinity([red, green, blue, flavor], self.scent);
        let faded = (Vec4::ONE - near.d2 * SHRINK).max(Vec4::ZERO);
        self.mate.add(kin * call * faded * faded, near.offset);
    }
}

vectorized! {
    fn hear(me: &Presence, callers: &Vicinity<CALL_TRAITS>) -> Trace {
        let mut ears = Ears {
            scent: me.scent,
            mate: Tracer::default(),
        };
        callers.feel(me.position, CALL_RANGE, &mut ears);
        ears.mate.trace()
    }
}

impl Feelers<'_> {
    fn traces(&self) -> Traces {
        let kin = self.kin.trace();
        Traces {
            forage: self.forage.trace(),
            prey: self.prey.trace(),
            mate: Trace::default(),
            kin,
            company: self.company(&kin),
            threat: self.threat.trace(),
            nearest: self.nearest.min_element(),
            touched: self.touched.map(|(_, index)| index),
        }
    }

    fn company(&self, nearest: &Trace) -> Vec3 {
        let (toward, distance) = nearest.source.normalize_and_length();
        if !self.me.sociable || nearest.strongest <= 0.0 {
            return toward;
        }
        let sum = |axes: [Vec4; 3]| Vec3::from_array(axes.map(Vec4::element_sum));
        let center = sum(self.center).normalize_or_zero();
        let course = sum(self.course) / nearest.total;
        let apart = (1.0 - distance / ELBOW_ROOM).max(0.0);
        let together = COHESION * center + (1.0 - COHESION) * course;
        (1.0 - apart) * together - apart * toward
    }
}

#[inline(always)]
fn affinity(scents: [Vec4; 4], mine: Vec4) -> Vec4 {
    let [red, green, blue, flavor] = scents;
    let apart = differences([red, green, blue], mine) + (flavor - mine.w).abs();
    (Vec4::ONE - STRANGENESS * apart).max(Vec4::ZERO)
}

#[inline(always)]
fn differences([red, green, blue]: [Vec4; 3], mine: Vec4) -> Vec4 {
    (red - mine.x).abs() + (green - mine.y).abs() + (blue - mine.z).abs()
}

fn saturate(strength: f32) -> f32 {
    strength / (strength + 1.0)
}

pub(crate) fn likeness(a: Vec4, b: Vec4) -> f32 {
    (1.0 - STRANGENESS * (a - b).abs().element_sum()).max(0.0)
}

pub(crate) fn energy_signal(o: &OrganismState) -> f32 {
    let energy = o.energy.max(0.0);
    energy / (energy + o.life.max_health.max(1.0))
}

pub(crate) fn health_signal(o: &OrganismState) -> f32 {
    (o.life.stamina * o.life.health / o.life.max_health.max(1.0)).clamp(0.0, 1.0)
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
