use super::*;

fn capacity(sensory: u32, hidden: u32) -> u32 {
    (sensory + hidden) * (hidden + ACTION_COUNT_U32)
}

fn pair_index(edge: &SynapseGene, sensory: u32, hidden: u32) -> u32 {
    let (pre, post) = edge.key();
    let row = if pre.0 < INTER_NEURON_ID_BASE {
        pre.0
    } else {
        sensory + (pre.0 - INTER_NEURON_ID_BASE)
    };
    let col = if post.action_index().is_some() {
        hidden + (post.0 - ACTION_NEURON_ID_BASE)
    } else {
        post.0 - INTER_NEURON_ID_BASE
    };
    row * (hidden + ACTION_COUNT_U32) + col
}

fn new_edge<R: Rng + ?Sized>(index: u32, sensory: u32, hidden: u32, rng: &mut R) -> SynapseGene {
    let row = index / (hidden + ACTION_COUNT_U32);
    let col = index % (hidden + ACTION_COUNT_U32);
    SynapseGene {
        pre_neuron_id: if row < sensory {
            NeuronId(row)
        } else {
            inter_neuron_id(row - sensory)
        },
        post_neuron_id: if col < hidden {
            inter_neuron_id(col)
        } else {
            action_neuron_id((col - hidden) as usize)
        },
        weight: sample_synapse_weight(INITIAL_SYNAPSE_EXCITATORY_PROBABILITY, rng),
    }
}

pub(super) fn sample_seed_edges<R: Rng + ?Sized>(
    receptors: usize,
    hidden: u32,
    count: u32,
    rng: &mut R,
) -> Vec<SynapseGene> {
    let sensory = SensoryReceptor::count(receptors);
    let total = capacity(sensory, hidden);
    let indices = rand::seq::index::sample(rng, total as usize, count.min(total) as usize);
    let mut edges: Vec<_> = indices
        .into_iter()
        .map(|i| new_edge(i as u32, sensory, hidden, rng))
        .collect();
    edges.sort_unstable_by_key(SynapseGene::key);
    edges
}

pub(crate) fn add_synapse<R: Rng + ?Sized>(genome: &mut OrganismGenome, rng: &mut R) {
    let sensory = SensoryReceptor::count(genome.topology.visual_receptors.len());
    let hidden = genome.brain.inter.len() as u32;
    let edges = &mut genome.brain.edges;
    let available = capacity(sensory, hidden) - edges.len() as u32;
    if available == 0 {
        return;
    }

    let mut index = rng.random_range(0..available);
    let mut position = 0;
    for edge in edges.iter() {
        if pair_index(edge, sensory, hidden) > index {
            break;
        }
        index += 1;
        position += 1;
    }
    edges.insert(position, new_edge(index, sensory, hidden, rng));
}

pub(crate) fn sample_synapse_weight<R: Rng + ?Sized>(
    excitatory_probability: f32,
    rng: &mut R,
) -> f32 {
    let z = standard_normal(rng);
    let magnitude = (SYNAPSE_WEIGHT_LOG_NORMAL_MU + SYNAPSE_WEIGHT_LOG_NORMAL_SIGMA * z)
        .exp()
        .clamp(SYNAPSE_STRENGTH_MIN, SYNAPSE_STRENGTH_MAX);
    if rng.random::<f32>() < excitatory_probability {
        magnitude
    } else {
        -magnitude
    }
}
