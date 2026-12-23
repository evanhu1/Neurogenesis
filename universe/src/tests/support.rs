use super::*;
use crate::organism::refresh_base_metabolic_cost;
use kernel::SpeciesId;

pub(crate) trait IntoEnergy {
    fn into_energy(self) -> f32;
}

impl IntoEnergy for i32 {
    fn into_energy(self) -> f32 {
        self as f32
    }
}

impl IntoEnergy for u32 {
    fn into_energy(self) -> f32 {
        self as f32
    }
}

impl IntoEnergy for f32 {
    fn into_energy(self) -> f32 {
        self
    }
}

impl IntoEnergy for f64 {
    fn into_energy(self) -> f32 {
        self as f32
    }
}

pub(crate) fn test_genome() -> OrganismGenome {
    OrganismGenome::test_fixture()
}

pub(crate) fn stable_test_config() -> Settings {
    Settings {
        environment: EnvironmentSettings {
            world_width: 10,
            num_organisms: 10,
            food_energy: 10.0,
            food_regrowth_interval: 10,
            food_regrowth_jitter: 2,
            food_fertility_threshold: 0.6,
            food_fertility_jitter_strength: 1.0,
        },
        genome: GenomeSettings {
            num_neurons: 1,
            num_synapses: 0,
            recurrent_inputs: false,
            body_mass: 300,
            max_organism_age: 500,
            hebb_eta_gain: 0.0,
            eligibility_retention: 0.9,
        },
        mutation: MutationRates {
            global_mutation_rate_modifier: 1.0,
            ..MutationRates::default()
        },
        organism: OrganismSettings {
            interaction_fov_deg: 90.0,
            vision_distance: 2,
            passive_metabolism_cost_per_unit: 0.005,
            body_mass_metabolic_cost_coeff: 1.0,
            motor_energy_cost: 1.0,
            force_random_actions: false,
            consume_on_kill: false,
        },
        brain: LearningSettings {
            runtime_plasticity_enabled: true,
            age_of_maturity: 0,
            juvenile_eta_scale: 0.5,
            max_weight_delta_per_tick: 0.05,
            synapse_prune_threshold: 0.01,
        },
    }
}

pub(crate) fn test_config(world_width: u32, num_organisms: u32) -> Settings {
    let mut config = stable_test_config();
    config.environment.world_width = world_width;
    config.environment.num_organisms = num_organisms;
    config
}

fn forced_brain_with_action(
    preferred_action: Option<(ActionType, f32)>,
    confidence: f32,
) -> BrainState {
    let sensory = vec![make_sensory_neuron(
        0,
        SensoryReceptor::Vision {
            receptor: 0,
            channel: VisionChannel::Green,
        },
    )];
    let inter_id = NeuronId(1000);
    let inter_bias = confidence;
    let inter_synapses: Vec<SynapseEdge> = ActionType::ALL
        .iter()
        .copied()
        .enumerate()
        .map(|(idx, action_type)| SynapseEdge {
            pre_neuron_id: inter_id,
            post_neuron_id: NeuronId(2000 + idx as u32),
            weight: match preferred_action {
                Some((motor, sign)) if motor == action_type => 8.0 * sign,
                _ => 0.0,
            },
            eligibility: 0.0,
            pending_coactivation: 0.0,
        })
        .collect();
    let synapse_count = inter_synapses.len() as u32;
    let inter_state = inter_bias.clamp(-0.999_999, 0.999_999).atanh();
    let inter = vec![InterNeuronState {
        neuron: NeuronState {
            neuron_id: inter_id,
            neuron_type: NeuronType::Inter,
            bias: inter_bias,
            activation: confidence,
        },
        state: inter_state,
        alpha: 1.0,
        synapses: inter_synapses,
        action_synapse_start: 0,
    }];
    let action: Vec<_> = ActionType::ALL
        .iter()
        .copied()
        .enumerate()
        .map(|(idx, action_type)| make_action_neuron(2000 + idx as u32, action_type))
        .collect();

    BrainState {
        sensory,
        inter,
        action,
        synapse_count,
        sensory_mean_activation: vec![0.0],
        inter_mean_activation: vec![0.0],
        action_mean_activation: vec![0.0; ActionType::ALL.len()],
        means_initialized: false,
    }
}

pub(crate) fn make_single_action_organism(
    id: u64,
    position: Vec3,
    facing: Orientation,
    preferred_action: Option<(ActionType, f32)>,
    confidence: f32,
    energy: impl IntoEnergy,
) -> OrganismState {
    let energy = energy.into_energy();
    let initial_energy = if energy <= 0.0 { 10.0 } else { energy };
    let genome = test_genome();
    let mut life = Life::new(
        &genome,
        forced_brain_with_action(preferred_action, confidence),
    );
    life.health = initial_energy;
    life.max_health = initial_energy;
    OrganismState {
        id: OrganismId(id),
        species_id: SpeciesId(id),
        position,
        generation: 0,
        age_turns: 0,
        facing,
        energy: initial_energy,
        reproductions_count: 0,
        color: genome.lifecycle.body_color,
        genome,
        life,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn make_organism(
    id: u64,
    position: Vec3,
    facing: Orientation,
    wants_move: bool,
    turn_left: bool,
    turn_right: bool,
    confidence: f32,
    energy: impl IntoEnergy,
) -> OrganismState {
    let preferred_action = if wants_move {
        Some((ActionType::Thrust, 1.0))
    } else if turn_left && !turn_right {
        Some((ActionType::Yaw, -1.0))
    } else if turn_right && !turn_left {
        Some((ActionType::Yaw, 1.0))
    } else {
        None
    };
    make_single_action_organism(id, position, facing, preferred_action, confidence, energy)
}

pub(crate) fn configure_sim(sim: &mut Simulation, mut organisms: Vec<OrganismState>) {
    let coeff = sim.settings().organism.body_mass_metabolic_cost_coeff;
    for organism in &mut organisms {
        refresh_base_metabolic_cost(&mut organism.life, coeff);
    }
    organisms.sort_by_key(|organism| organism.id);
    let (universe, world) = sim.parts_mut();
    universe.environment.regrowth.clear();
    world
        .replace_bodies(organisms, Vec::new())
        .expect("test bodies should not overlap");
}

pub(super) const FORWARD: Orientation = Orientation(Quat::IDENTITY);
pub(super) const POS_Y: Orientation = Orientation(Quat::from_xyzw(0.5, 0.5, 0.5, 0.5));

pub(crate) fn plant(sim: &mut Simulation, position: Vec3) {
    let energy = sim.settings().environment.food_energy;
    let (_, world) = sim.parts_mut();
    world.place(position, energy, FoodKind::Plant, PLANT_COLOR);
}

pub(crate) fn saved(sim: &Simulation) -> Vec<u8> {
    let mut bytes = Vec::new();
    sim.save(&mut bytes).expect("simulation should serialize");
    bytes
}

pub(crate) fn tick_once(sim: &mut Simulation) -> TickDelta {
    sim.tick()
}

pub(crate) fn move_map(delta: &TickDelta) -> HashMap<OrganismId, (Vec3, Vec3)> {
    delta
        .moves
        .iter()
        .map(|movement| (movement.id, (movement.from, movement.to)))
        .collect()
}

pub(crate) fn assert_no_overlap(sim: &Simulation) {
    sim.validate_state()
        .expect("all bodies have disjoint volumes and the index matches live bodies");
}
