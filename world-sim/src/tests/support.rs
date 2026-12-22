use super::*;
use types::TickDelta;

pub(super) trait IntoEnergy {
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

fn finalize_test_organism(mut organism: OrganismState) -> OrganismState {
    let coeff = stable_test_config().body_mass_metabolic_cost_coeff;
    crate::metabolism::refresh_organism_base_metabolic_cost(&mut organism, coeff);
    organism
}

pub(super) fn test_genome() -> OrganismGenome {
    OrganismGenome::test_fixture()
}

pub(super) fn stable_test_config() -> WorldConfig {
    WorldConfig::test_fixture()
}

pub(super) fn test_config(world_width: u32, num_organisms: u32) -> WorldConfig {
    let mut config = stable_test_config();
    config.world_width = world_width;
    config.num_organisms = num_organisms;
    config
}

fn forced_brain(
    wants_move: bool,
    turn_left: bool,
    turn_right: bool,
    confidence: f32,
) -> BrainState {
    let preferred_action = if wants_move {
        ActionType::Forward
    } else if turn_left && !turn_right {
        ActionType::TurnLeft
    } else if turn_right && !turn_left {
        ActionType::TurnRight
    } else {
        ActionType::Idle
    };
    forced_brain_with_action(preferred_action, confidence)
}

fn forced_brain_with_action(preferred_action: ActionType, confidence: f32) -> BrainState {
    let sensory = vec![make_sensory_neuron(
        0,
        SensoryReceptor::Vision {
            sector: types::VisionSector::Forward,
            channel: types::VisionChannel::Green,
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
            weight: if action_type == preferred_action {
                8.0
            } else {
                -8.0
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

pub(super) fn make_single_action_organism(
    id: u64,
    position: Vec3,
    facing: Orientation,
    preferred_action: ActionType,
    confidence: f32,
    energy: impl IntoEnergy,
) -> OrganismState {
    let energy = energy.into_energy();
    let initial_energy = if energy <= 0.0 { 10.0 } else { energy };
    finalize_test_organism(OrganismState {
        id: OrganismId(id),
        species_id: types::SpeciesId(id),
        position,
        generation: 0,
        age_turns: 0,
        facing,
        energy: initial_energy,
        health: initial_energy,
        max_health: initial_energy,
        energy_at_last_sensing: initial_energy,
        damage_taken_last_turn: 0.0,
        consumptions_count: 0,
        plant_consumptions_count: 0,
        prey_consumptions_count: 0,
        reproductions_count: 0,
        last_action_taken: ActionType::Idle,
        base_metabolic_cost: 0.0,
        #[cfg(feature = "instrumentation")]
        instrumentation: Default::default(),
        brain: forced_brain_with_action(preferred_action, confidence),
        genome: test_genome(),
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn make_organism(
    id: u64,
    position: Vec3,
    facing: Orientation,
    wants_move: bool,
    turn_left: bool,
    turn_right: bool,
    confidence: f32,
    energy: impl IntoEnergy,
) -> OrganismState {
    let energy = energy.into_energy();
    let initial_energy = if energy <= 0.0 { 10.0 } else { energy };
    finalize_test_organism(OrganismState {
        id: OrganismId(id),
        species_id: types::SpeciesId(id),
        position,
        generation: 0,
        age_turns: 0,
        facing,
        energy: initial_energy,
        health: initial_energy,
        max_health: initial_energy,
        energy_at_last_sensing: initial_energy,
        damage_taken_last_turn: 0.0,
        consumptions_count: 0,
        plant_consumptions_count: 0,
        prey_consumptions_count: 0,
        reproductions_count: 0,
        last_action_taken: ActionType::Idle,
        base_metabolic_cost: 0.0,
        #[cfg(feature = "instrumentation")]
        instrumentation: Default::default(),
        brain: forced_brain(wants_move, turn_left, turn_right, confidence),
        genome: test_genome(),
    })
}

pub(super) fn configure_sim(sim: &mut Simulation, mut organisms: Vec<OrganismState>) {
    let coeff = sim.config.body_mass_metabolic_cost_coeff;
    for organism in &mut organisms {
        crate::metabolism::refresh_organism_base_metabolic_cost(organism, coeff);
    }
    organisms.sort_by_key(|organism| organism.id);
    sim.organisms = organisms;
    sim.foods.clear();
    sim.next_food_id = 0;
    sim.next_organism_id = sim
        .organisms
        .iter()
        .map(|organism| organism.id.0)
        .max()
        .map_or(0, |max_id| max_id + 1);
    sim.food_regrowth_schedule.clear();
    sim.terrain.clear();
    sim.space = Space::new(&sim.config);
    for o in &sim.organisms {
        assert!(!sim.space.blocked(o.position, ORGANISM_RADIUS));
        sim.space.insert(Body::organism(o));
    }
    sim.turn = 0;
    sim.metrics = MetricsSnapshot::default();
    sim.refresh_population_metrics();
}

pub(super) const FORWARD: Orientation = Orientation(Quat::IDENTITY);
pub(super) const POS_Y: Orientation = Orientation(Quat::from_xyzw(0.5, 0.5, 0.5, 0.5));

pub(super) fn terrain(sim: &mut Simulation, position: Vec3, terrain_type: TerrainType) {
    let t = TerrainBody {
        position,
        radius: 0.45,
        terrain_type,
        visual: types::terrain_visual(terrain_type),
    };
    sim.space.insert(Body::terrain(sim.terrain.len(), &t));
    sim.terrain.push(t);
}

pub(super) fn plant(sim: &mut Simulation, position: Vec3) {
    let f = FoodState {
        id: FoodId(0),
        position,
        energy: sim.config.food_energy,
        kind: types::FoodKind::Plant,
        visual: types::food_visual(types::FoodKind::Plant),
    };
    sim.space.insert(Body::food(&f));
    sim.foods.push(f);
    sim.next_food_id = 1;
}

pub(super) fn tick_once(sim: &mut Simulation) -> TickDelta {
    sim.tick()
}

pub(super) fn move_map(delta: &TickDelta) -> HashMap<OrganismId, (Vec3, Vec3)> {
    delta
        .moves
        .iter()
        .map(|movement| (movement.id, (movement.from, movement.to)))
        .collect()
}

pub(super) fn assert_no_overlap(sim: &Simulation) {
    sim.validate_state()
        .expect("all bodies have disjoint volumes and the index matches live bodies");
}
