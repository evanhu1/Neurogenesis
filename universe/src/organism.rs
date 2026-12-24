use crate::parts::{Action, Cues, Drives, Life, Motors, Sense, Senses};
use crate::water::{Water, CELL};
use crate::{Genome, OrganismState, World};
use kernel::{EntityId, Newborn, Orientation, RgbColor, Space, Vec2, Vec3};
use std::f32::consts::TAU;

const REACH: f32 = 0.3;
const BITE: f32 = 0.9;
const FUSSINESS: f32 = 20.0;
const TURNING: f32 = 1.0;
const SWIMMING: f32 = 0.001;
const LEAST: f32 = 40.0;
pub(crate) const RIPE: f32 = 150.0;
const SPAN: f32 = 2.0;
const FEEL: f32 = 6.0;

pub fn hue(angle: f32) -> RgbColor {
    let [r, g, b] = [0.0, 1.0, 2.0].map(|third| 0.5 + 0.5 * (angle - third * TAU / 3.0).cos());
    RgbColor { r, g, b }
}

pub(crate) fn odors(scent: RgbColor) -> Vec3 {
    Vec3::new(scent.r, scent.g, scent.b)
}

pub fn fit(mouth: f32, scent: RgbColor) -> f32 {
    1.0 / (1.0 + FUSSINESS * odors(hue(mouth)).distance_squared(odors(scent)))
}

pub(crate) fn dead(o: &OrganismState) -> bool {
    o.energy < LEAST
}

pub(crate) fn effort(o: &OrganismState) -> f32 {
    SWIMMING * o.energy * o.life.motors.thrust
}

pub(crate) fn touched(o: &OrganismState, space: &Space) -> Option<EntityId> {
    space.nearest_ahead(o, REACH * o.energy.cbrt())
}

pub(crate) fn bite(o: &OrganismState, scent: RgbColor) -> f32 {
    BITE * o.energy.cbrt().powi(2) * fit(o.life.motors.mouth, scent)
}

pub(crate) fn heading(o: &OrganismState) -> Orientation {
    o.facing.steer(TURNING * o.life.motors.turn)
}

fn act(drives: &Drives, cues: &Cues) -> Motors {
    let drive = |action: Action| drives[action as usize].clamp(-1.0, 1.0);
    let pulls = drives.iter().zip(cues).map(|(want, way)| *want * *way);
    Motors {
        thrust: 0.5 + 0.5 * drive(Action::Thrust),
        turn: pulls.sum::<Vec2>().clamp_length_max(1.0),
        ripe: RIPE * (SPAN * drive(Action::Grow).max(0.0)).exp(),
        skin: drives[Action::Skin as usize],
        mouth: drives[Action::Mouth as usize],
    }
}

pub(crate) fn newborn(
    genome: Genome,
    position: Vec3,
    facing: Orientation,
    energy: f32,
) -> Newborn<Genome, Life> {
    let mut life = Life::default();
    life.senses[Sense::Always as usize] = 1.0;
    life.drives = genome.think(&life.senses);
    life.motors = act(&life.drives, &life.cues);
    Newborn {
        position,
        facing,
        energy,
        color: hue(life.motors.skin),
        life,
        genome,
    }
}

pub(crate) fn sense(o: &OrganismState, world: &World, water: &Water) -> (Senses, Cues) {
    let sniff = |way: Vec3| water.smell(o.position + CELL * (o.facing.0 * way));
    let [right, left, up, down] = [Vec3::Z, Vec3::NEG_Z, Vec3::Y, Vec3::NEG_Y].map(sniff);
    let around = right + left + up + down + 1.0;
    let (sideways, upward) = ((right - left) / around, (up - down) / around);
    let mut cues = Cues::default();
    for (cue, odor) in cues.iter_mut().zip(0..3) {
        *cue = Vec2::new(sideways[odor], upward[odor]);
    }
    let mut senses = Senses::default();
    senses[Sense::Always as usize] = 1.0;
    let cells = &o.life.drives[Action::Cell1 as usize..];
    for (cell, was) in senses[Sense::Cell1 as usize..].iter_mut().zip(cells) {
        *cell = was.clamp(-1.0, 1.0);
    }
    if let Some((id, offset)) = world.space().nearest_organism(o, FEEL) {
        let other = &world.organisms()[world.organism_index(id).expect("indexed body")];
        let way = o.facing.0.inverse() * offset.normalize_or_zero();
        cues[Action::WantNear as usize] = Vec2::new(way.z, way.y);
        senses[Sense::Prey as usize] = fit(o.life.motors.mouth, other.color);
        senses[Sense::Danger as usize] = fit(other.life.motors.mouth, o.color);
    }
    (senses, cues)
}

pub(crate) fn decide(o: &OrganismState, (senses, cues): (Senses, Cues)) -> Life {
    let drives = o.genome.think(&senses);
    Life {
        motors: act(&drives, &cues),
        cues,
        senses,
        drives,
        bitten: 0.0,
        ..o.life
    }
}
