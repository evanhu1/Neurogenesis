use crate::parts::{self, Constants};
use crate::{Brain, Environment, Genome, Mutation, OrganismState};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub environment: <Environment as parts::Environment>::Settings,
    pub genome: <Genome as parts::Genome>::Settings,
    pub mutation: Mutation,
    pub organism: <OrganismState as parts::Organism>::Settings,
    pub brain: <Brain as parts::Brain>::Settings,
}

impl Constants for Settings {
    fn validate(&self) -> Result<(), String> {
        self.environment.validate()?;
        self.genome.validate()?;
        self.mutation.validate()?;
        self.organism.validate()?;
        self.brain.validate()
    }
}
