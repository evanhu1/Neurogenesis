use super::*;

const FOUNDER_URGE: f32 = 0.5;
const FEEDING_REFLEX: [(ActionType, f32); 2] =
    [(ActionType::Mouth, 1.0), (ActionType::Thrust, -1.0)];
const FOUNDER_LOG_MASS_STDDEV: f32 = 1.2;
const FOUNDER_DIET_SKEW: i32 = 3;

pub(super) fn generate(
    config: &GenomeSettings,
    scent: Option<kernel::RgbColor>,
    stock: &mut impl Rng,
    rng: &mut impl Rng,
) -> OrganismGenome {
    let num_neurons = config.num_neurons.min(MAX_INTER_NEURONS);
    let inter = (0..num_neurons)
        .map(|_| HiddenGene {
            bias: sample_initial_bias(rng),
            log_time_constant: sample_initial_log_time_constant(rng),
        })
        .collect();
    let action_biases = std::array::from_fn(|i| match ActionType::ALL[i] {
        ActionType::Yaw | ActionType::Pitch => 0.0,
        ActionType::Thrust | ActionType::Reproduce => {
            (FOUNDER_URGE + sample_initial_bias(rng)).min(BIAS_MAX)
        }
        _ => sample_initial_bias(rng),
    });
    let mut edges = synapses::sample_seed_edges(num_neurons, config.num_synapses, rng);
    for (motor, weight) in FEEDING_REFLEX {
        let reflex = SynapseGene {
            pre_neuron_id: NeuronId(SensoryReceptor::Taste as u32),
            post_neuron_id: action_neuron_id(motor.index()),
            weight,
        };
        match edges.binary_search_by_key(&reflex.key(), SynapseGene::key) {
            Ok(at) => edges[at] = reflex,
            Err(at) => edges.insert(at, reflex),
        }
    }
    let size = (FOUNDER_LOG_MASS_STDDEV * standard_normal(rng)).exp();
    let body_mass = (config.body_mass as f32 * size) as u32;

    let genome = OrganismGenome {
        topology: TopologyGenes {
            recurrent_inputs: config.recurrent_inputs,
        },
        lifecycle: LifecycleGenes {
            scent: scent.unwrap_or_else(|| sample_scent(stock)),
            diet: stock.random::<f32>().powi(FOUNDER_DIET_SKEW),
            body_mass: body_mass.clamp(MIN_BODY_MASS, MAX_BODY_MASS),
            max_organism_age: config.max_organism_age,
        },
        plasticity: PlasticityGenes {
            hebb_eta_gain: config.hebb_eta_gain,
            eligibility_retention: config.eligibility_retention,
        },
        brain: BrainTopology {
            inter,
            action_biases,
            edges,
        },
    };
    debug_assert!(validation::valid(&genome));
    genome
}
