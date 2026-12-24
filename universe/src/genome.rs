use crate::parts::{Action, Drives, Sense, Senses, ACTIONS};
use rand::Rng;
use rand_distr::StandardNormal;
use serde::{Deserialize, Serialize};
use strum::VariantArray;

const RATE: f32 = 0.3;
const STEP: f32 = 0.15;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Link {
    pub from: Sense,
    pub to: Action,
    pub weight: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Genome {
    pub links: Vec<Link>,
}

impl Genome {
    pub fn think(&self, senses: &Senses) -> Drives {
        let mut drives = [0.0; ACTIONS];
        for link in &self.links {
            drives[link.to as usize] += link.weight * senses[link.from as usize];
        }
        drives
    }

    pub(crate) fn mutate(&mut self, rng: &mut impl Rng) {
        for link in &mut self.links {
            if happens(rng) {
                link.weight += STEP * normal(rng);
            }
        }
        if happens(rng) && !self.links.is_empty() {
            let lost = rng.random_range(0..self.links.len());
            self.links.swap_remove(lost);
        }
        if happens(rng) {
            self.links.push(Link {
                from: any(rng),
                to: any(rng),
                weight: normal(rng),
            });
        }
    }
}

fn happens(rng: &mut impl Rng) -> bool {
    rng.random::<f32>() < RATE
}

fn any<T: VariantArray + Copy>(rng: &mut impl Rng) -> T {
    T::VARIANTS[rng.random_range(0..T::VARIANTS.len())]
}

pub(crate) fn normal(rng: &mut impl Rng) -> f32 {
    rng.sample(StandardNormal)
}
