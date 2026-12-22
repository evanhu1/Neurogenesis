use super::synapse_creation::add_synapse_genes;
use super::*;

pub fn align_genome_vectors<R: Rng + ?Sized>(genome: &mut OrganismGenome, rng: &mut R) {
    genome.topology.num_neurons = genome.topology.num_neurons.min(MAX_INTER_NEURONS);
    genome.topology.num_synapses = genome
        .topology
        .num_synapses
        .min(max_possible_synapses(genome.topology.num_neurons));

    let target_inter_len = genome.topology.num_neurons as usize;
    align_vec_to(&mut genome.brain.inter_biases, target_inter_len, || {
        sample_initial_bias(rng)
    });
    align_vec_to(
        &mut genome.brain.inter_log_time_constants,
        target_inter_len,
        || sample_initial_log_time_constant(rng),
    );
    align_vec_to(&mut genome.brain.action_biases, ACTION_COUNT, || {
        sample_initial_bias(rng)
    });

    for bias in genome
        .brain
        .inter_biases
        .iter_mut()
        .chain(genome.brain.action_biases.iter_mut())
    {
        if !bias.is_finite() {
            *bias = sample_initial_bias(rng);
        }
    }
    for log_tau in genome.brain.inter_log_time_constants.iter_mut() {
        if !log_tau.is_finite() {
            *log_tau = sample_initial_log_time_constant(rng);
        }
    }

    sanitize_synapse_genes(genome);

    genome.topology.num_synapses = genome.brain.edges.len() as u32;
}

pub fn valid_seed_rates(config: &SeedGenomeConfig) -> bool {
    mutation_rates::seed_mutation_rate_values(config)
        .iter()
        .all(|r| (0.0..=1.0).contains(r))
}

pub fn valid_traits(genome: &OrganismGenome) -> bool {
    let p = &genome.plasticity;
    let c = genome.lifecycle.body_color;
    (types::MIN_BODY_MASS..=types::MAX_BODY_MASS).contains(&genome.lifecycle.body_mass)
        && genome.lifecycle.max_organism_age > 0
        && c.r.is_finite()
        && c.g.is_finite()
        && c.b.is_finite()
        && (0.0..=1.0).contains(&p.eligibility_retention)
        && [
            p.hebb_eta_gain,
            p.juvenile_eta_scale,
            p.synapse_prune_threshold,
            p.max_weight_delta_per_tick,
        ]
        .iter()
        .all(|v| v.is_finite() && *v >= 0.0)
        && (p.hebb_eta_gain * p.juvenile_eta_scale).is_finite()
        && mutation_rates::mutation_rate_gene_values(genome)
            .iter()
            .all(|r| (0.0..=1.0).contains(r))
}

pub fn valid_genome(genome: &OrganismGenome) -> bool {
    let count = genome.topology.num_neurons;
    let brain = &genome.brain;
    valid_traits(genome)
        && count <= MAX_INTER_NEURONS
        && (MIN_VISION_DISTANCE..=MAX_VISION_DISTANCE).contains(&genome.topology.vision_distance)
        && brain.inter_biases.len() == count as usize
        && brain.inter_log_time_constants.len() == count as usize
        && brain.action_biases.len() == ACTION_COUNT
        && brain
            .inter_biases
            .iter()
            .chain(&brain.inter_log_time_constants)
            .chain(&brain.action_biases)
            .all(|v| v.is_finite())
        && brain.edges.len() == genome.topology.num_synapses as usize
        && valid_synapses(genome)
}

fn valid_synapses(genome: &OrganismGenome) -> bool {
    genome
        .brain
        .edges
        .windows(2)
        .all(|w| synapse_key_cmp(&w[0], &w[1]).is_lt())
        && genome.brain.edges.iter().all(|edge| {
            is_valid_synapse_pair(
                edge.pre_neuron_id,
                edge.post_neuron_id,
                genome.topology.num_neurons,
            ) && edge.weight == constrain_weight(edge.weight)
        })
}

pub(super) fn reconcile_synapse_count<R: Rng + ?Sized>(genome: &mut OrganismGenome, rng: &mut R) {
    debug_assert!(valid_synapses(genome));

    let target = genome.topology.num_synapses as usize;
    if genome.brain.edges.len() < target {
        add_synapse_genes(genome, target - genome.brain.edges.len(), rng);
        sort_synapse_genes(&mut genome.brain.edges);
    }

    genome.topology.num_synapses = genome.brain.edges.len() as u32;
}

pub(super) fn sanitize_synapse_genes(genome: &mut OrganismGenome) {
    let num_neurons = genome.topology.num_neurons;
    genome.brain.edges.retain(|edge| {
        edge.weight.is_finite()
            && is_valid_synapse_pair(edge.pre_neuron_id, edge.post_neuron_id, num_neurons)
    });

    for edge in &mut genome.brain.edges {
        edge.weight = constrain_weight(edge.weight);
    }

    sort_synapse_genes(&mut genome.brain.edges);
    genome.brain.edges.dedup_by(|a, b| {
        a.pre_neuron_id == b.pre_neuron_id && a.post_neuron_id == b.post_neuron_id
    });
}

pub(super) fn is_valid_synapse_pair(pre: NeuronId, post: NeuronId, num_neurons: u32) -> bool {
    if !is_valid_pre_id(pre, num_neurons) || !is_valid_post_id(post, num_neurons) {
        return false;
    }

    true
}

fn is_valid_pre_id(id: NeuronId, num_neurons: u32) -> bool {
    id.0 < SENSORY_COUNT || id.inter_index(num_neurons as usize).is_some()
}

fn is_valid_post_id(id: NeuronId, num_neurons: u32) -> bool {
    id.inter_index(num_neurons as usize).is_some() || id.action_index().is_some()
}

pub(super) fn sort_synapse_genes(edges: &mut [SynapseGene]) {
    edges
        .sort_unstable_by(|a, b| synapse_key_cmp(a, b).then_with(|| a.weight.total_cmp(&b.weight)));
}

fn synapse_key_cmp(a: &SynapseGene, b: &SynapseGene) -> Ordering {
    a.pre_neuron_id
        .cmp(&b.pre_neuron_id)
        .then_with(|| a.post_neuron_id.cmp(&b.post_neuron_id))
}
