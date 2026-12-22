use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use universe::OrganismState;

const MAX_SAMPLES: usize = 256;
const INITIAL_STRIDE: u64 = 10;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineageSample {
    pub turn: u64,
    pub counts: BTreeMap<u64, u32>,
}

impl LineageSample {
    pub fn new(turn: u64, organisms: &[OrganismState]) -> Self {
        let mut counts = BTreeMap::new();
        for organism in organisms {
            *counts.entry(organism.species_id.0).or_insert(0) += 1;
        }
        Self { turn, counts }
    }

    pub fn population(&self) -> u32 {
        self.counts.values().sum()
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct LineageHistory {
    stride: u64,
    samples: Vec<LineageSample>,
}

impl LineageHistory {
    pub fn new(turn: u64, organisms: &[OrganismState]) -> Self {
        Self {
            stride: INITIAL_STRIDE,
            samples: vec![LineageSample::new(turn, organisms)],
        }
    }

    pub fn samples(&self) -> &[LineageSample] {
        &self.samples
    }

    pub fn observe(&mut self, turn: u64, organisms: &[OrganismState]) {
        if !turn.is_multiple_of(self.stride) {
            return;
        }
        self.samples.push(LineageSample::new(turn, organisms));
        if self.samples.len() > MAX_SAMPLES {
            self.stride *= 2;
            let (start, stride) = (self.samples[0].turn, self.stride);
            self.samples
                .retain(|sample| sample.turn == start || sample.turn.is_multiple_of(stride));
        }
    }
}
