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

    // Padding fixes lengths but leaves existing entries untouched; a NaN
    // bias/log-tau from malformed intake would flow through `express_genome`
    // and poison activations exactly like a NaN synapse weight (see
    // `sanitize_synapse_genes`), and `perturb_clamped` propagates NaN, so it
    // would persist heritably. Resample non-finite entries; well-formed
    // genomes draw no RNG, preserving bit-for-bit determinism.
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

    // `sanitize_synapse_genes` may have dropped/deduped malformed edges;
    // reconcile the count so the first `mutate_genome` on a malformed
    // founder doesn't treat the stale target as a request to grow brand-new
    // random synapses. No-op for well-formed genomes.
    genome.topology.num_synapses = genome.brain.edges.len() as u32;
}

pub fn valid_seed_rates(config: &SeedGenomeConfig) -> bool {
    mutation_rates::seed_mutation_rate_values(config)
        .iter()
        .all(|r| (0.0..=1.0).contains(r))
}

/// Check inherited traits before accepting an external founder. Malformed
/// connectivity can be repaired by align_genome_vectors, invalid rates cannot.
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

/// Expressions index inherited vectors by neuron id. Validate these once on
/// file intake as well as in debug builds at mutation time.
pub fn valid_genome(genome: &OrganismGenome) -> bool {
    let count = genome.topology.num_neurons;
    let brain = &genome.brain;
    valid_traits(genome)
        && count <= MAX_INTER_NEURONS
        && (MIN_MUTATED_VISION_DISTANCE..=MAX_MUTATED_VISION_DISTANCE)
            .contains(&genome.topology.vision_distance)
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
    // Every mutation operator maintains sorted-unique (pre, post) keys
    // (sorted-position inserts in topology.rs, the strictly monotone ID remap
    // in `mutate_remove_neuron`), pair validity (candidates are enumerated
    // from the valid ranges only), and constrained finite weights
    // (`constrain_weight` / clamped weight sampling), and disk intake runs
    // the full `sanitize_synapse_genes` in `align_genome_vectors` — so an
    // unconditional exit sanitize is pure re-verification. Keep it
    // debug-only.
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
    // Non-finite weights must be dropped here: `constrain_weight` propagates
    // NaN (NaN != 0.0, NaN.signum() is NaN, clamp keeps NaN), so a NaN weight
    // from malformed intake (e.g. an external founder snapshot) would otherwise be
    // copied verbatim into the runtime brain and poison all activations.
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

    // Inter-neuron self-connections are permitted: they act as gated memory
    // cells because inter→inter edges read previous-tick activations in
    // `evaluate_brain`, so a self-edge lets a neuron retain/gate its own
    // state across ticks (useful for reversal learning / adaptation).
    true
}

fn is_valid_pre_id(id: NeuronId, num_neurons: u32) -> bool {
    is_sensory_id(id) || is_inter_id(id, num_neurons)
}

fn is_valid_post_id(id: NeuronId, num_neurons: u32) -> bool {
    is_inter_id(id, num_neurons) || is_action_id(id)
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
