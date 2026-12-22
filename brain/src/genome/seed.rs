use super::*;

pub fn generate_seed_genome<R: Rng + ?Sized>(
    config: &SeedGenomeConfig,
    rng: &mut R,
) -> OrganismGenome {
    let num_neurons = config.num_neurons.min(MAX_INTER_NEURONS);
    let inter = (0..num_neurons)
        .map(|_| HiddenGene {
            bias: sample_initial_bias(rng),
            log_time_constant: sample_initial_log_time_constant(rng),
        })
        .collect();
    let action_biases = std::array::from_fn(|_| sample_initial_bias(rng));

    let genome = OrganismGenome {
        topology: TopologyGenes {
            visual_receptors: vec![VisualReceptor::default()],
            vision_distance: config.vision_distance,
            recurrent_inputs: config.recurrent_inputs,
        },
        lifecycle: LifecycleGenes {
            body_color: sample_body_color(rng),
            body_mass: config.body_mass,
            max_organism_age: config.max_organism_age,
        },
        plasticity: PlasticityGenes {
            hebb_eta_gain: config.hebb_eta_gain,
            eligibility_retention: config.eligibility_retention,
        },
        brain: BrainTopology {
            inter,
            action_biases,
            edges: synapse_creation::sample_seed_edges(1, num_neurons, config.num_synapses, rng),
        },
    };
    debug_assert!(valid_genome(&genome));
    genome
}
