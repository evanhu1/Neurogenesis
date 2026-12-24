use crate::parts::{Drives, Senses, ACTIONS};
use kernel::Vec3;
use rand::seq::IteratorRandom;
use rand::Rng;
use rand_distr::StandardNormal;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Genome {
    pub skin: Vec3,
    pub mouth: Vec3,
    pub nose: Vec3,
    pub weights: [Senses; ACTIONS],
}

impl Genome {
    pub fn think(&self, senses: &Senses) -> Drives {
        let drive = |weights: Senses| weights.iter().zip(senses).map(|(w, s)| w * s).sum();
        self.weights.map(drive)
    }

    pub(crate) fn mutate(&mut self, rng: &mut impl Rng) {
        let scents = [&mut self.skin, &mut self.mouth, &mut self.nose];
        let odors = scents.into_iter().flat_map(|scent| scent.as_mut());
        let genes = odors.chain(self.weights.iter_mut().flatten());
        *genes.choose(rng).unwrap() += rng.sample::<f32, _>(StandardNormal);
        for scent in [&mut self.skin, &mut self.mouth, &mut self.nose] {
            *scent = scent.clamp(Vec3::ZERO, Vec3::ONE);
        }
    }
}
