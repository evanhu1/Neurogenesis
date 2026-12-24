use crate::genome::normal;
use crate::organism::hue;
use crate::parts::FoodKind;
use crate::{Settings, World};
use kernel::{wrap, RgbColor, Vec3, ITEM_RADIUS};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::f32::consts::TAU;

const RISING: f32 = 0.01;
const FADING: f32 = 0.003;
const WIDE: f32 = 3.5;

pub struct Bloom {
    pub place: Vec3,
    pub scent: RgbColor,
}

pub fn blooms(settings: &Settings, seed: u64) -> impl Iterator<Item = Bloom> {
    let width = settings.world_width as f32;
    let mut rng = ChaCha8Rng::seed_from_u64(!seed);
    (0..settings.blooms).map(move |_| Bloom {
        place: anywhere(width, &mut rng),
        scent: hue(TAU * rng.random::<f32>()),
    })
}

pub(crate) fn renew(settings: &Settings, world: &mut World) {
    let mut rng = ChaCha8Rng::seed_from_u64(world.seed());
    rng.set_stream(world.turn() + 1);
    let adrift = world.items().iter();
    let faded = adrift.filter(|_| rng.random::<f32>() < FADING);
    for id in faded.map(|food| food.id).collect::<Vec<_>>() {
        world.take(id);
    }
    world.clear_removed();
    let alive = world.organisms().iter().map(|o| o.energy);
    let adrift = world.items().iter().map(|food| food.energy);
    let dissolved = settings.matter - alive.chain(adrift).sum::<f32>();
    let parcel = RISING * dissolved.max(0.0) / settings.blooms as f32;
    for bloom in blooms(settings, world.seed()) {
        let drift = Vec3::from_array(std::array::from_fn(|_| normal(&mut rng)));
        let place = wrap(bloom.place + WIDE * drift, world.width());
        if parcel > 0.0 && !world.space().blocked(place, ITEM_RADIUS) {
            world.place(place, parcel, FoodKind::Plankton, bloom.scent);
        }
    }
}

pub(crate) fn anywhere(width: f32, rng: &mut impl Rng) -> Vec3 {
    width * Vec3::from_array(rng.random())
}
