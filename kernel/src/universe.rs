use crate::{Organism, TickDelta, World};
use serde::{de::DeserializeOwned, Serialize};
use std::fmt::Debug;

pub trait Data: Clone + Debug + PartialEq + Send + Sync + Serialize + DeserializeOwned {}
impl<T: Clone + Debug + PartialEq + Send + Sync + Serialize + DeserializeOwned> Data for T {}

pub trait Universe: Clone + Debug + Send + Serialize + DeserializeOwned {
    const NAME: &'static str;
    type Settings: Data + Default;
    type Genome: Data;
    type Life: Data;
    type Kind: Data;

    fn validate(settings: &Self::Settings) -> Result<(), String>;

    fn width(settings: &Self::Settings) -> u32;

    fn start(settings: &Self::Settings, founders: &[Self::Genome], world: &mut World<Self>)
        -> Self;

    fn step(&mut self, settings: &Self::Settings, world: &mut World<Self>);
}

pub type OrganismOf<U> = Organism<<U as Universe>::Genome, <U as Universe>::Life>;
pub type DeltaOf<U> =
    TickDelta<<U as Universe>::Genome, <U as Universe>::Life, <U as Universe>::Kind>;
