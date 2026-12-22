use super::*;

pub fn express_genome(genome: &OrganismGenome) -> BrainState {
    let num_inter = genome.topology.num_neurons as usize;
    debug_assert_eq!(genome.brain.inter_biases.len(), num_inter);
    debug_assert_eq!(genome.brain.inter_log_time_constants.len(), num_inter);

    let sensory = SensoryReceptor::ordered()
        .enumerate()
        .map(|(idx, receptor)| make_sensory_neuron(idx as u32, receptor))
        .collect::<Vec<_>>();

    let mut inter = Vec::with_capacity(num_inter);
    for i in 0..genome.topology.num_neurons {
        let idx = i as usize;
        let bias = genome.brain.inter_biases[idx];
        let log_time_constant = genome.brain.inter_log_time_constants[idx];
        let alpha = if genome.topology.recurrent_inputs {
            inter_alpha_from_log_time_constant(log_time_constant)
        } else {
            1.0
        };
        inter.push(InterNeuronState {
            neuron: make_neuron(inter_neuron_id(i), NeuronType::Inter, bias),
            state: 0.0,
            alpha,
            synapses: Vec::new(),
            action_synapse_start: 0,
        });
    }

    let mut action = Vec::with_capacity(ACTION_COUNT);
    for (idx, action_type) in ActionType::ALL.iter().copied().enumerate() {
        action.push(make_action_neuron(action_neuron_id(idx).0, action_type));
    }

    let num_sensory = sensory.len();
    let num_inter = inter.len();
    let mut brain = BrainState {
        sensory,
        inter,
        action,
        synapse_count: 0,
        sensory_mean_activation: vec![0.0; num_sensory],
        inter_mean_activation: vec![0.0; num_inter],
        action_mean_activation: vec![0.0; ACTION_COUNT],
        means_initialized: false,
    };
    wire_birth_synapses_from_genome(genome, &mut brain.sensory, &mut brain.inter);
    refresh_action_synapse_starts_and_count(&mut brain);
    brain
}

pub fn make_sensory_neuron(id: u32, receptor: SensoryReceptor) -> SensoryNeuronState {
    SensoryNeuronState {
        neuron: make_neuron(NeuronId(id), NeuronType::Sensory, 0.0),
        receptor,
        synapses: Vec::new(),
        action_synapse_start: 0,
    }
}

pub fn make_action_neuron(id: u32, action_type: ActionType) -> ActionNeuronState {
    ActionNeuronState {
        neuron_id: NeuronId(id),
        logit: 0.0,
        action_type,
    }
}

fn wire_birth_synapses_from_genome(
    genome: &OrganismGenome,
    sensory: &mut [SensoryNeuronState],
    inter: &mut [InterNeuronState],
) {
    for edge in &genome.brain.edges {
        let post_is_inter = edge.post_neuron_id.inter_index(inter.len()).is_some();
        if !post_is_inter && edge.post_neuron_id.action_index().is_none() {
            continue;
        }

        if edge.pre_neuron_id.0 < SENSORY_COUNT {
            let Some(pre) = sensory.get_mut(edge.pre_neuron_id.0 as usize) else {
                continue;
            };
            if !genome.topology.recurrent_inputs
                && matches!(
                    pre.receptor,
                    SensoryReceptor::LastActionForward | SensoryReceptor::LastActionEat
                )
            {
                continue;
            }
            pre.synapses.push(runtime_edge_from_gene(edge));
            continue;
        }

        if post_is_inter && !genome.topology.recurrent_inputs {
            continue;
        }
        if let Some(idx) = edge.pre_neuron_id.inter_index(inter.len()) {
            inter[idx].synapses.push(runtime_edge_from_gene(edge));
        }
    }
}

fn runtime_edge_from_gene(gene: &SynapseGene) -> SynapseEdge {
    debug_assert_eq!(gene.weight, constrain_weight(gene.weight));
    SynapseEdge {
        pre_neuron_id: gene.pre_neuron_id,
        post_neuron_id: gene.post_neuron_id,
        weight: gene.weight,
        eligibility: 0.0,
        pending_coactivation: 0.0,
    }
}

fn make_neuron(id: NeuronId, neuron_type: NeuronType, bias: f32) -> NeuronState {
    NeuronState {
        neuron_id: id,
        neuron_type,
        bias,
        activation: 0.0,
    }
}
