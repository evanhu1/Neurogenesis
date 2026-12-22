use crate::{Condition, Organism, World};
use serde::{de::DeserializeOwned, Serialize};
use std::fmt::Debug;

pub trait Universe: Clone + Debug + Send + Serialize + DeserializeOwned {
    const NAME: &'static str;
    type Settings: Clone + Debug + Default + PartialEq + Serialize + DeserializeOwned;
    type Genome: Clone + Debug + PartialEq + Send + Sync + Serialize + DeserializeOwned;
    type Life: Clone + Debug + PartialEq + Send + Sync + Serialize + DeserializeOwned;

    fn width(settings: &Self::Settings) -> u32;

    fn start(
        settings: Self::Settings,
        founders: &[Self::Genome],
        world: &mut World<Self::Genome, Self::Life>,
    ) -> Result<Self, String>;

    fn step(&mut self, world: &mut World<Self::Genome, Self::Life>);

    fn settings(&self) -> &Self::Settings;

    fn condition(organism: &Organism<Self::Genome, Self::Life>) -> Condition;

    fn validate(&self, world: &World<Self::Genome, Self::Life>) -> Result<(), String>;
}
