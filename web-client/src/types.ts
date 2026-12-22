export type Position = [x: number, y: number, z: number];
export type Orientation = [x: number, y: number, z: number, w: number];

export type OrganismId = number;
export type SpeciesId = number;
export type FoodId = number;
export type NeuronId = number;

export type RgbColor = {
  r: number;
  g: number;
  b: number;
};

export type VisualProperties = {
  r: number;
  g: number;
  b: number;
  opacity: number;
  shape: number;
};

export type ActionType =
  | 'Idle'
  | 'TurnLeft'
  | 'TurnRight'
  | 'PitchUp'
  | 'PitchDown'
  | 'Forward'
  | 'Eat'
  | 'Attack'
  | 'Reproduce';

export type FoodKind = 'Plant' | 'Corpse';
export type TerrainType = 'Spikes' | 'Mountain';
export type VisionChannel = 'Red' | 'Green' | 'Blue' | 'Shape';

export type NeuronType = 'Sensory' | 'Inter' | 'Action';

export type VisionSector =
  | 'Forward' | 'Right' | 'UpRight' | 'Up' | 'UpLeft'
  | 'Left' | 'DownLeft' | 'Down' | 'DownRight';

export type TopologyGenes = {
  recurrent_inputs: boolean;
  num_neurons: number;
  num_synapses: number;
  vision_distance: number;
};

export type LifecycleGenes = {
  body_color: RgbColor;
  age_of_maturity: number;
  body_mass: number;
  max_organism_age: number;
};

export type PlasticityGenes = {
  hebb_eta_gain: number;
  juvenile_eta_scale: number;
  eligibility_retention: number;
  max_weight_delta_per_tick: number;
  synapse_prune_threshold: number;
};

export type MutationRateGenes = {
  recurrent_inputs: number;
  age_of_maturity: number;
  body_mass: number;
  max_organism_age: number;
  vision_distance: number;
  hebb_eta_gain: number;
  juvenile_eta_scale: number;
  inter_bias: number;
  inter_update_rate: number;
  eligibility_retention: number;
  synapse_prune_threshold: number;
  synapse_weight_perturbation: number;
  add_synapse: number;
  remove_synapse: number;
  remove_neuron: number;
  add_neuron_split_edge: number;
  max_weight_delta_per_tick: number;
};

export type SeedGenomeConfig = {
  recurrent_inputs: boolean;
  mutation_rate_recurrent_inputs: number;
  num_neurons: number;
  num_synapses: number;
  vision_distance: number;
  age_of_maturity: number;
  body_mass: number;
  max_organism_age: number;
  hebb_eta_gain: number;
  juvenile_eta_scale: number;
  eligibility_retention: number;
  max_weight_delta_per_tick: number;
  synapse_prune_threshold: number;
  mutation_rate_age_of_maturity: number;
  mutation_rate_body_mass: number;
  mutation_rate_max_organism_age: number;
  mutation_rate_vision_distance: number;
  mutation_rate_hebb_eta_gain: number;
  mutation_rate_juvenile_eta_scale: number;
  mutation_rate_inter_bias: number;
  mutation_rate_inter_update_rate: number;
  mutation_rate_eligibility_retention: number;
  mutation_rate_synapse_prune_threshold: number;
  mutation_rate_synapse_weight_perturbation: number;
  mutation_rate_add_synapse: number;
  mutation_rate_remove_synapse: number;
  mutation_rate_remove_neuron: number;
  mutation_rate_add_neuron_split_edge: number;
  mutation_rate_max_weight_delta_per_tick: number;
};

export type WorldConfig = {
  vision_fov_deg: number;
  interaction_fov_deg: number;
  world_width: number;
  num_organisms: number;
  food_energy: number;
  passive_metabolism_cost_per_unit: number;
  body_mass_metabolic_cost_coeff: number;
  move_action_energy_cost: number;
  action_temperature: number;
  intent_parallel_threads: number;
  food_regrowth_interval: number;
  food_regrowth_jitter: number;
  food_fertility_threshold: number;
  food_fertility_jitter_strength: number;
  terrain_noise_scale: number;
  terrain_threshold: number;
  spike_density: number;
  global_mutation_rate_modifier: number;
  meta_mutation_enabled: boolean;
  runtime_plasticity_enabled: boolean;
  force_random_actions: boolean;
  consume_on_kill: boolean;
  seed_genome_config: SeedGenomeConfig;
};

export type SynapseEdge = {
  pre_neuron_id: NeuronId;
  post_neuron_id: NeuronId;
  weight: number;
  eligibility: number;
  pending_coactivation: number;
};

export type SynapseGene = {
  pre_neuron_id: NeuronId;
  post_neuron_id: NeuronId;
  weight: number;
};

export type BrainTopology = {
  inter_biases: number[];
  inter_log_time_constants: number[];
  action_biases: number[];
  edges: SynapseGene[];
};

export type OrganismGenome = {
  topology: TopologyGenes;
  lifecycle: LifecycleGenes;
  plasticity: PlasticityGenes;
  mutation_rates: MutationRateGenes;
  brain: BrainTopology;
};

export type NeuronState = {
  neuron_id: NeuronId;
  neuron_type: NeuronType;
  bias: number;
  activation: number;
};

export type SensoryReceptor =
  | { receptor_type: 'Vision'; sector: VisionSector; channel: VisionChannel }
  | { receptor_type: 'ContactAhead' }
  | { receptor_type: 'Energy' }
  | { receptor_type: 'Health' }
  | { receptor_type: 'EnergyDelta' }
  | { receptor_type: 'ReproductionReady' }
  | { receptor_type: 'LastActionForward' }
  | { receptor_type: 'LastActionEat' };

export type SensoryNeuronState = {
  neuron: NeuronState;
  synapses: SynapseEdge[];
  action_synapse_start: number;
} & SensoryReceptor;

export type InterNeuronState = {
  neuron: NeuronState;
  alpha: number;
  state: number;
  synapses: SynapseEdge[];
  action_synapse_start: number;
};

export type ActionNeuronState = {
  neuron_id: NeuronId;
  logit: number;
  action_type: ActionType;
};

export type BrainState = {
  sensory: SensoryNeuronState[];
  inter: InterNeuronState[];
  action: ActionNeuronState[];
  synapse_count: number;
  sensory_mean_activation: number[];
  inter_mean_activation: number[];
  action_mean_activation: number[];
  means_initialized: boolean;
};

export type OrganismInstrumentationState = {
  inter_ema: number[];
};

export type ApiOrganismState = {
  id: OrganismId;
  species_id: SpeciesId;
  position: Position;
  generation: number;
  age_turns: number;
  facing: Orientation;
  energy: number;
  health: number;
  max_health: number;
  energy_at_last_sensing: number;
  damage_taken_last_turn: number;
  consumptions_count: number;
  plant_consumptions_count: number;
  prey_consumptions_count: number;
  reproductions_count: number;
  last_action_taken: ActionType;
  base_metabolic_cost: number;
  instrumentation: OrganismInstrumentationState;
  brain: BrainState;
  genome: OrganismGenome;
};

export type OrganismState = ApiOrganismState & {
  reproduction_ready: boolean;
};

export type WorldOrganismState = {
  id: OrganismId;
  species_id: SpeciesId;
  position: Position;
  generation: number;
  age_turns: number;
  facing: Orientation;
  energy: number;
  health: number;
  max_health: number;
  damage_taken_last_turn: number;
  consumptions_count: number;
  plant_consumptions_count: number;
  prey_consumptions_count: number;
  reproductions_count: number;
  visual: VisualProperties;
  vision_distance: number;
};

export type FoodState = {
  id: FoodId;
  position: Position;
  energy: number;
  kind: FoodKind;
  visual: VisualProperties;
};

export type ApiMetricsSnapshot = {
  turns: number;
  organisms: number;
  synapse_ops_last_turn: number;
  actions_applied_last_turn: number;
  consumptions_last_turn: number;
  predations_last_turn: number;
  total_consumptions: number;
  reproductions_last_turn: number;
  starvations_last_turn: number;
  age_deaths_last_turn: number;
};

export type MetricsSnapshot = ApiMetricsSnapshot & {
  species_counts: Record<string, number>;
};

export type TerrainBody = {
  position: Position;
  terrain_type: TerrainType;
  radius: number;
  visual: VisualProperties;
};

export type ApiWorldSnapshot = {
  turn: number;
  rng_seed: number;
  config: WorldConfig;
  organism_radius: number;
  food_radius: number;
  vision_half_angle_deg: number;
  fovea_half_angle_deg: number;
  interaction_half_angle_deg: number;
  interaction_reach: number;
  organisms: WorldOrganismState[];
  foods: FoodState[];
  terrain: TerrainBody[];
  metrics: ApiMetricsSnapshot;
};

export type WorldSnapshot = Omit<ApiWorldSnapshot, 'metrics'> & {
  metrics: MetricsSnapshot;
};

export type ApiNewWorldRequest = {
  name?: string;
  seed?: number;
  config?: string;
  set?: string[];
  scale?: [number, number];
  threads?: number;
  report_every?: number;
  founder_genomes?: OrganismGenome[];
};

export type ApiStepRequest = { count: number };
export type ApiRunToRequest = { turn: number };

export type ApiWorldResponse = {
  name: string;
  snapshot: ApiWorldSnapshot;
};

export type WorldResponse = Omit<ApiWorldResponse, 'snapshot'> & {
  snapshot: WorldSnapshot;
};

export type FounderEntry = {
  genome: OrganismGenome;
  organism_id: OrganismId;
  generation: number;
  source_world: string;
  source_turn: number;
};

export type EntityId =
  | { entity_type: 'Organism'; id: OrganismId }
  | { entity_type: 'Food'; id: FoodId };

export type ReproductionEvent = {
  parent_id: OrganismId;
  parent_species_id: SpeciesId;
  parent_age_turns: number;
  parent_generation: number;
  investment_energy: number;
  parent_energy_after_event: number;
  child_id: OrganismId;
};

export type RemovedEntityPosition = {
  entity_id: EntityId;
  position: Position;
};

export type OrganismMove = { id: OrganismId; from: Position; to: Position };
export type OrganismFacing = { id: OrganismId; facing: Orientation };

export type ApiVitals = [
  id: OrganismId,
  energy: number,
  health: number,
  damage_taken_last_turn: number,
  plant_consumptions_count: number,
  prey_consumptions_count: number,
  reproductions_count: number,
];

export type ApiTickDelta = {
  vitals: ApiVitals[];
  turn: number;
  moves: OrganismMove[];
  facing_updates: OrganismFacing[];
  removed_positions: RemovedEntityPosition[];
  spawned: WorldOrganismState[];
  reproduction_events: ReproductionEvent[];
  food_spawned: FoodState[];
  metrics: ApiMetricsSnapshot;
};

export type Vitals = Pick<WorldOrganismState,
  'id' | 'energy' | 'health' | 'damage_taken_last_turn' |
  'consumptions_count' | 'plant_consumptions_count' | 'prey_consumptions_count' |
  'reproductions_count'>;
export type TickDelta = Omit<ApiTickDelta, 'vitals'> & { vitals: Vitals[] };

export type ApiOrganismDetail = {
  turn: number;
  organism: ApiOrganismState;
  reproduction_ready: boolean;
  active_action_neuron_id: NeuronId | null;
};

export type OrganismDetail = Omit<ApiOrganismDetail, 'organism' | 'reproduction_ready'> & {
  organism: OrganismState;
};

export type ApiErrorData = {
  code: string;
  message: string;
};

export type ApiStreamFrame =
  | { type: 'StateSnapshot'; data: ApiWorldSnapshot }
  | { type: 'TickDelta'; data: ApiTickDelta }
  | { type: 'OrganismDetail'; data: ApiOrganismDetail }
  | { type: 'Saved'; data: { turn: number } }
  | { type: 'Error'; data: ApiErrorData };

export type StreamFrame =
  | { type: 'StateSnapshot'; data: WorldSnapshot }
  | { type: 'TickDelta'; data: TickDelta }
  | { type: 'OrganismDetail'; data: OrganismDetail }
  | Extract<ApiStreamFrame, {type: 'Saved' | 'Error'}>;

export type StreamControl =
  | { type: 'Pause' }
  | { type: 'Speed'; tps: number }
  | { type: 'Focus'; id: OrganismId | null };

export type StatsSummary = {
  n: number;
  min: number;
  p50: number;
  mean: number;
  p90: number;
  max: number;
};

type Counts = {
  organism_turns: number;
  plant_meals: number;
  prey_meals: number;
  carrion_meals: number;
  prey_opportunities: number;
  attacks_in_reach: number;
  kills: number;
  births: number;
  deaths: number;
  survival_eligible: number;
  survived: number;
};

type Outcomes = {
  counts: Counts;
  plant_consumption_rate: number | null;
  prey_consumption_rate: number | null;
  carrion_consumption_rate: number | null;
  attack_opportunity_rate: number | null;
  offspring_survival_rate: number | null;
};

export type OutcomeRates = Omit<Outcomes, 'counts'>;

export type ScorecardInterval = Outcomes & {
  tick: number;
  pop: number;
};

type Scorecard = Outcomes & {
  window_start_tick: number;
  window_end_tick: number;
  survival_age: number;
  living_descendants: number;
};

type RecordedScorecard = Scorecard & {
  intervals: number;
  partial: boolean;
};

type ScorecardHistory = {
  report_every: number;
  window_start_tick: number;
  window_end_tick: number;
  intervals: ScorecardInterval[];
};

export type ScorecardView = RecordedScorecard & {
  scaled: boolean;
  granular: ScorecardHistory;
};

type Deaths = {
  total: number;
  starvation: number;
  age: number;
  predation: number;
  other: number;
};

export type EcoTrajectory = {
  ticks: number;
  population_series: number[];
  food_series: number[];
  births_per_tick: number;
  deaths_per_tick: number;
  deaths_by_cause: Deaths;
  consumptions_per_tick: number;
  predations_per_tick: number;
  carrying_capacity_est: number;
};

type Food = { plants: number; corpses: number; total_energy: number };

type Census = {
  turn: number;
  population: number;
  descendants: number;
  food: Food;
};

export type EcoView = Census & {
  trajectory: EcoTrajectory | null;
  note?: string;
};

type GenerationDistribution = { stats: StatsSummary | null; histogram: number[] };
type LineageCount = { species_id: number; count: number; pct: number };
type FounderLineages = { distinct: number; top: LineageCount[] };

export type LineageView = {
  population: number;
  generation: GenerationDistribution;
  generation_time: number | null;
  lineages: FounderLineages;
};

export type GenomeGeneStat = { group: string; stats: StatsSummary | null };
type MutationActivity = 'hot' | 'cold';
export type GenomeMutationRate = { mean: number; state: MutationActivity };

type GenomeDrift = {
  baseline_turn: number | null;
  drift: Record<string, number>;
};

export type GenomeView = Partial<GenomeDrift> & {
  population: number;
  genes: Record<string, GenomeGeneStat>;
  mutation_rates: Record<string, GenomeMutationRate>;
};

export const SERIES_COLUMNS = [
  'population',
  'descendants',
  'food',
  'births',
  'deaths',
  'consumptions',
  'predations',
  'reproductions',
  'plant_consumption_rate',
  'prey_consumption_rate',
  'carrion_consumption_rate',
  'attack_opportunity_rate',
  'offspring_survival_rate',
  'pop',
] as const;

export type SeriesColumn = (typeof SERIES_COLUMNS)[number];
export type TimeseriesData = Partial<Record<SeriesColumn, (number | null)[]>>;

export const DEFAULT_SERIES: readonly SeriesColumn[] = [
  'population', 'food', 'plant_consumption_rate', 'prey_consumption_rate', 'carrion_consumption_rate',
];

export const FIND_FIELDS = [
  'id', 'x', 'y', 'z', 'energy', 'health', 'max_health', 'age', 'generation', 'species',
  'consumptions', 'plant', 'prey', 'reproductions', 'neurons', 'synapses', 'vision',
  'body_mass', 'reproduction_ready', 'recurrent_inputs', 'hebb_eta', 'hue',
] as const;
export type FindField = (typeof FIND_FIELDS)[number];

export type FindRow = Record<string, number | boolean>;
export type FindResult = { matched: number; shown: number; rows: FindRow[] };
