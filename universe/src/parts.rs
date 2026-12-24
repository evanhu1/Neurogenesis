use kernel::{Item, Vec2};
use serde::{Deserialize, Serialize};
use strum::VariantArray;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, VariantArray)]
pub enum Sense {
    Prey,
    Danger,
    Always,
    Cell1,
    Cell2,
    Cell3,
    Cell4,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, VariantArray)]
pub enum Action {
    WantRed,
    WantGreen,
    WantBlue,
    WantNear,
    Thrust,
    Grow,
    Skin,
    Mouth,
    Cell1,
    Cell2,
    Cell3,
    Cell4,
}

pub const SENSES: usize = Sense::VARIANTS.len();
pub const ACTIONS: usize = Action::VARIANTS.len();
pub const CUES: usize = Action::WantNear as usize + 1;

pub type Senses = [f32; SENSES];
pub type Drives = [f32; ACTIONS];
pub type Cues = [Vec2; CUES];

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
pub struct Motors {
    pub thrust: f32,
    pub turn: Vec2,
    pub ripe: f32,
    pub skin: f32,
    pub mouth: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Life {
    pub cues: Cues,
    pub senses: Senses,
    pub drives: Drives,
    pub motors: Motors,
    pub bitten: f32,
    pub meals: Meals,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
pub struct Meals {
    pub plankton: u32,
    pub remains: u32,
    pub prey: u32,
}

impl Meals {
    pub(crate) fn add(&mut self, food: Option<FoodKind>) {
        *match food {
            Some(FoodKind::Plankton) => &mut self.plankton,
            Some(FoodKind::Remains) => &mut self.remains,
            None => &mut self.prey,
        } += 1;
    }
}

pub type Food = Item<FoodKind>;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum FoodKind {
    Plankton,
    Remains,
}
