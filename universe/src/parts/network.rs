use super::ActionType;
use serde::{Deserialize, Serialize};
use strum::VariantArray;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NeuronId(pub u32);

pub const INTER_NEURON_ID_BASE: u32 = 1000;
pub const ACTION_NEURON_ID_BASE: u32 = 2000;
pub const MAX_INTER_NEURONS: u32 = ACTION_NEURON_ID_BASE - INTER_NEURON_ID_BASE;

impl ActionType {
    pub fn from_neuron_id(id: NeuronId) -> Option<Self> {
        id.action_index().map(|index| Self::ALL[index])
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum NeuronType {
    Sensory,
    Inter,
    Action,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, VariantArray)]
pub enum Signal {
    Food,
    Kin,
    Threat,
    Light,
}

impl Signal {
    pub const ALL: &'static [Self] = Self::VARIANTS;
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, VariantArray)]
#[serde(tag = "receptor_type")]
pub enum SensoryReceptor {
    Food,
    Kin,
    Threat,
    Light,
    Course,
    Taste,
    Likeness,
    Size,
    Energy,
    Fullness,
    Health,
    Pain,
}

impl SensoryReceptor {
    pub const ALL: &'static [Self] = Self::VARIANTS;
    pub const COUNT: u32 = Self::ALL.len() as u32;

    pub fn from_neuron_id(id: NeuronId) -> Option<Self> {
        Self::ALL.get(id.0 as usize).copied()
    }
}

pub fn inter_neuron_id(index: u32) -> NeuronId {
    NeuronId(INTER_NEURON_ID_BASE + index)
}

pub fn action_neuron_id(index: usize) -> NeuronId {
    NeuronId(ACTION_NEURON_ID_BASE + index as u32)
}

impl NeuronId {
    pub fn inter_index(self, count: usize) -> Option<usize> {
        let index = self.0.checked_sub(INTER_NEURON_ID_BASE)? as usize;
        (index < count).then_some(index)
    }

    pub fn action_index(self) -> Option<usize> {
        let index = self.0.checked_sub(ACTION_NEURON_ID_BASE)? as usize;
        (index < ActionType::ALL.len()).then_some(index)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SynapseEdge {
    pub pre_neuron_id: NeuronId,
    pub post_neuron_id: NeuronId,
    pub weight: f32,
    pub eligibility: f32,
    pub pending_coactivation: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NeuronState {
    pub neuron_id: NeuronId,
    pub neuron_type: NeuronType,
    pub bias: f32,
    pub activation: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SensoryNeuronState {
    pub neuron: NeuronState,
    #[serde(flatten)]
    pub receptor: SensoryReceptor,
    pub synapses: Vec<SynapseEdge>,
    pub action_synapse_start: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InterNeuronState {
    pub neuron: NeuronState,
    pub state: f32,
    pub alpha: f32,
    pub synapses: Vec<SynapseEdge>,
    pub action_synapse_start: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ActionNeuronState {
    pub neuron_id: NeuronId,
    pub bias: f32,
    pub activation: f32,
    pub action_type: ActionType,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BrainState {
    pub sensory: Vec<SensoryNeuronState>,
    pub inter: Vec<InterNeuronState>,
    pub action: Vec<ActionNeuronState>,
    pub synapse_count: u32,
    pub sensory_mean_activation: Vec<f32>,
    pub inter_mean_activation: Vec<f32>,
    pub action_mean_activation: Vec<f32>,
    pub means_initialized: bool,
}

#[cfg(test)]
mod tests {
    use super::{NeuronId, SensoryReceptor, Signal};

    #[test]
    fn sensory_receptors_start_with_every_signal() {
        for (id, receptor) in SensoryReceptor::ALL.iter().enumerate() {
            assert_eq!(
                SensoryReceptor::from_neuron_id(NeuronId(id as u32)),
                Some(*receptor)
            );
        }
        for (signal, receptor) in Signal::ALL.iter().zip(SensoryReceptor::ALL) {
            assert_eq!(format!("{signal:?}"), format!("{receptor:?}"));
        }
    }
}
