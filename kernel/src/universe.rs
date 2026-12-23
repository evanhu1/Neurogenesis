use crate::{Organism, World};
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
    type Metrics: Data + Default;

    fn width(settings: &Self::Settings) -> u32;

    fn start(
        settings: Self::Settings,
        founders: &[Self::Genome],
        world: &mut World<Self>,
    ) -> Result<Self, String>;

    fn step(&mut self, world: &mut World<Self>);

    fn settings(&self) -> &Self::Settings;

    fn settings_mut(&mut self) -> &mut Self::Settings;

    fn validate(&self, world: &World<Self>) -> Result<(), String>;
}

pub type OrganismOf<U> = Organism<<U as Universe>::Genome, <U as Universe>::Life>;
