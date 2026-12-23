use super::*;

pub(super) fn mutate_remove_synapse(genome: &mut OrganismGenome) {
    let edges = &mut genome.brain.edges;
    let strength = |&at: &usize| edges[at].weight.abs();
    let weakest = (0..edges.len()).min_by(|a, b| strength(a).total_cmp(&strength(b)));
    if let Some(at) = weakest {
        edges.remove(at);
    }
}

pub(super) fn mutate_remove_neuron<R: Rng + ?Sized>(genome: &mut OrganismGenome, rng: &mut R) {
    if genome.brain.inter.is_empty() {
        return;
    }
    let index = rng.random_range(0..genome.brain.inter.len());
    let removed = inter_neuron_id(index as u32);
    genome.brain.inter.remove(index);

    genome.brain.edges.retain_mut(|edge| {
        if edge.pre_neuron_id == removed || edge.post_neuron_id == removed {
            return false;
        }
        for id in [&mut edge.pre_neuron_id, &mut edge.post_neuron_id] {
            if *id > removed && id.0 < ACTION_NEURON_ID_BASE {
                id.0 -= 1;
            }
        }
        true
    });
}

pub(super) fn mutate_add_neuron_split_edge<R: Rng + ?Sized>(
    genome: &mut OrganismGenome,
    rng: &mut R,
) {
    let hidden = genome.brain.inter.len() as u32;
    if genome.brain.edges.is_empty() || hidden >= MAX_INTER_NEURONS {
        return;
    }

    let index = select_weighted_edge_index(&genome.brain.edges, rng);
    let edge = genome.brain.edges[index];

    let can_split = genome.topology.recurrent_inputs
        || (edge.post_neuron_id.action_index().is_some()
            && edge.pre_neuron_id.0 < INTER_NEURON_ID_BASE);
    if !can_split {
        return;
    }

    let gene = derive_split_neuron_params(&edge, genome, rng);
    let new_id = inter_neuron_id(hidden);
    genome.brain.inter.push(gene);
    genome.brain.edges.remove(index);
    let incoming = SynapseGene {
        pre_neuron_id: edge.pre_neuron_id,
        post_neuron_id: new_id,
        weight: 1.0,
    };
    let edges = &mut genome.brain.edges;
    let pos = edges.partition_point(|e| e.key() < incoming.key());
    edges.insert(pos, incoming);

    edges.push(SynapseGene {
        pre_neuron_id: new_id,
        ..edge
    });
}

fn derive_split_neuron_params<R: Rng + ?Sized>(
    edge: &SynapseGene,
    genome: &OrganismGenome,
    rng: &mut R,
) -> HiddenGene {
    let pre_tau = inter_log_time_constant_for_neuron(edge.pre_neuron_id, genome);
    let post_tau = inter_log_time_constant_for_neuron(edge.post_neuron_id, genome);
    let base_tau = match (pre_tau, post_tau) {
        (Some(pre), Some(post)) => 0.5 * (pre + post),
        (Some(v), None) | (None, Some(v)) => v,
        (None, None) => DEFAULT_INTER_LOG_TIME_CONSTANT,
    };
    let new_log_tau = perturb_clamped(
        base_tau,
        INTER_LOG_TIME_CONSTANT_PERTURBATION_STDDEV * NEW_NEURON_PERTURBATION_SCALE,
        INTER_LOG_TIME_CONSTANT_MIN,
        INTER_LOG_TIME_CONSTANT_MAX,
        rng,
    );
    let new_bias = perturb_clamped(
        0.0,
        BIAS_PERTURBATION_STDDEV * NEW_NEURON_PERTURBATION_SCALE,
        -BIAS_MAX,
        BIAS_MAX,
        rng,
    );

    HiddenGene {
        bias: new_bias,
        log_time_constant: new_log_tau,
    }
}

fn select_weighted_edge_index<R: Rng + ?Sized>(edges: &[SynapseGene], rng: &mut R) -> usize {
    if edges.len() <= 1 {
        return 0;
    }

    let total_weight: f32 = edges.iter().map(|edge| edge.weight.abs()).sum();
    let mut sample = rng.random_range(0.0..total_weight);
    for (idx, edge) in edges.iter().enumerate() {
        sample -= edge.weight.abs();
        if sample <= 0.0 {
            return idx;
        }
    }

    edges.len() - 1
}

fn inter_log_time_constant_for_neuron(neuron_id: NeuronId, genome: &OrganismGenome) -> Option<f32> {
    let idx = neuron_id.inter_index(genome.brain.inter.len())?;
    Some(genome.brain.inter[idx].log_time_constant)
}
