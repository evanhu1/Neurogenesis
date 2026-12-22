use super::sanitization::reconcile_synapse_count;
use super::*;

pub fn generate_seed_genome<R: Rng + ?Sized>(
    config: &SeedGenomeConfig,
    rng: &mut R,
) -> OrganismGenome {
    let num_neurons = config.num_neurons.min(MAX_INTER_NEURONS);
    let max_synapses = max_possible_synapses(num_neurons);
    let inter_biases = (0..num_neurons).map(|_| sample_initial_bias(rng)).collect();
    let inter_log_time_constants = (0..num_neurons)
        .map(|_| sample_initial_log_time_constant(rng))
        .collect();
    let action_biases = (0..ACTION_COUNT)
        .map(|_| sample_initial_bias(rng))
        .collect();

    let mut genome = OrganismGenome {
        topology: TopologyGenes {
            num_neurons,
            num_synapses: config.num_synapses.min(max_synapses),
            vision_distance: config.vision_distance,
            recurrent_inputs: config.recurrent_inputs,
        },
        lifecycle: LifecycleGenes {
            body_color: sample_body_color(rng),
            age_of_maturity: config.age_of_maturity,
            body_mass: config.body_mass,
            max_organism_age: config.max_organism_age,
        },
        plasticity: PlasticityGenes {
            hebb_eta_gain: config.hebb_eta_gain,
            juvenile_eta_scale: config.juvenile_eta_scale,
            eligibility_retention: config.eligibility_retention,
            max_weight_delta_per_tick: config.max_weight_delta_per_tick,
            synapse_prune_threshold: config.synapse_prune_threshold,
        },
        mutation_rates: mutation_rates::seed_rates(config),
        brain: BrainTopology {
            inter_biases,
            inter_log_time_constants,
            action_biases,
            edges: Vec::new(),
        },
    };
    reconcile_synapse_count(&mut genome, rng);
    genome
}
