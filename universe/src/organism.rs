use crate::parts::{Action, Cues, Life, Sense, Senses, CUES};
use crate::World;
use kernel::Vec3;

const FUSSINESS: f32 = 20.0;
const FEEL: f32 = 6.0;

pub fn fit(organ: Vec3, skin: Vec3) -> f32 {
    1.0 / (1.0 + FUSSINESS * organ.distance_squared(skin))
}

pub(crate) fn think(index: usize, world: &World) -> Life {
    let animals = world.organisms();
    let o = &animals[index];
    let (mut senses, mut cues, mut felt) = (Senses::default(), Cues::default(), [None; CUES]);
    let organs = [o.genome.mouth, o.genome.nose];
    world.neighbors(index, FEEL, |other, way, d2| {
        for (i, organ) in organs.into_iter().enumerate() {
            let pull = fit(organ, animals[other].genome.skin) / (1.0 + d2);
            if pull > senses[i] || pull == senses[i] && Some(other) < felt[i] {
                (senses[i], cues[i], felt[i]) = (pull, way.normalize_or_zero(), Some(other));
            }
        }
    });
    senses[Sense::Always as usize] = 1.0;
    let cells = &o.life.drives[Action::Cell1 as usize..];
    for (cell, was) in senses[Sense::Cell1 as usize..].iter_mut().zip(cells) {
        *cell = was.clamp(-1.0, 1.0);
    }
    Life {
        drives: o.genome.think(&senses),
        senses,
        cues,
        wound: 0.0,
        meals: o.life.meals,
        prey: felt[Sense::Prey as usize],
    }
}
