use kernel::Vec3;
use serde::{Deserialize, Serialize};
use strum::VariantArray;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, VariantArray)]
pub enum Sense {
    Prey,
    Scent,
    Always,
    Cell1,
    Cell2,
    Cell3,
    Cell4,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, VariantArray)]
pub enum Action {
    WantPrey,
    WantScent,
    Thrust,
    Cell1,
    Cell2,
    Cell3,
    Cell4,
}

pub const SENSES: usize = Sense::VARIANTS.len();
pub const ACTIONS: usize = Action::VARIANTS.len();
pub const CUES: usize = Action::WantScent as usize + 1;
pub const RIPE: f32 = 4.0;

pub type Senses = [f32; SENSES];
pub type Drives = [f32; ACTIONS];
pub type Cues = [Vec3; CUES];

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Life {
    pub senses: Senses,
    pub cues: Cues,
    pub drives: Drives,
    pub wound: f32,
    pub meals: Meals,
    #[serde(skip)]
    pub(crate) prey: Option<usize>,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
pub struct Meals {
    pub water: f32,
    pub prey: f32,
}

impl Life {
    pub fn thrust(&self) -> f32 {
        0.5 + 0.5 * self.drives[Action::Thrust as usize].clamp(-1.0, 1.0)
    }

    pub fn pull(&self) -> Vec3 {
        let pulls = self.drives.iter().zip(&self.cues);
        pulls.map(|(want, way)| *want * *way).sum()
    }
}
