use super::ActionType;
use serde::{Deserialize, Serialize};
use strum::VariantArray;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NeuronId(pub u32);

pub const MAX_VISUAL_RECEPTORS: usize = 32;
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
pub enum VisionChannel {
    Red,
    Green,
    Blue,
}

impl VisionChannel {
    pub const ALL: &'static [Self] = Self::VARIANTS;
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "receptor_type")]
pub enum SensoryReceptor {
    Vision {
        receptor: u32,
        channel: VisionChannel,
    },
    Energy,
    Health,
}

impl SensoryReceptor {
    const SCALARS: &'static [Self] = &[Self::Energy, Self::Health];
    pub const SCALAR_COUNT: u32 = Self::SCALARS.len() as u32;
    pub const CHANNEL_COUNT: u32 = VisionChannel::ALL.len() as u32;

    pub const fn count(receptors: usize) -> u32 {
        Self::SCALAR_COUNT + receptors as u32 * Self::CHANNEL_COUNT
    }

    pub fn ordered(receptors: usize) -> impl Iterator<Item = Self> {
        (0..Self::count(receptors)).map(Self::from_index)
    }

    pub fn from_neuron_id(id: NeuronId) -> Option<Self> {
        (id.0 < Self::count(MAX_VISUAL_RECEPTORS)).then(|| Self::from_index(id.0))
    }

    fn from_index(index: u32) -> Self {
        match index.checked_sub(Self::SCALAR_COUNT) {
            None => Self::SCALARS[index as usize],
            Some(input) => Self::Vision {
                receptor: input / Self::CHANNEL_COUNT,
                channel: VisionChannel::ALL[(input % Self::CHANNEL_COUNT) as usize],
            },
        }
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
    use super::{NeuronId, SensoryReceptor, VisionChannel};

    #[test]
    fn sensory_receptors_include_scalars_plus_rgb_per_visual_receptor() {
        let receptors = SensoryReceptor::ordered(2).collect::<Vec<_>>();
        let mut expected = vec![SensoryReceptor::Energy, SensoryReceptor::Health];
        for receptor in 0..2 {
            for channel in [
                VisionChannel::Red,
                VisionChannel::Green,
                VisionChannel::Blue,
            ] {
                expected.push(SensoryReceptor::Vision { receptor, channel });
            }
        }
        assert_eq!(receptors, expected);
        for (id, receptor) in receptors.into_iter().enumerate() {
            assert_eq!(
                SensoryReceptor::from_neuron_id(NeuronId(id as u32)),
                Some(receptor)
            );
        }
    }
}
