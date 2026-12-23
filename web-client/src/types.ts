export type Position = [x: number, y: number, z: number];
export type Orientation = [x: number, y: number, z: number, w: number];

export type OrganismId = number;
export type ItemId = number;
export type NeuronId = number;

export type RgbColor = {
  r: number;
  g: number;
  b: number;
};

export type ActionType =
  | 'Thrust' | 'Yaw' | 'Pitch' | 'Mouth' | 'Reproduce'
  | 'WantFood' | 'WantMate' | 'WantKin' | 'WantThreat' | 'WantLight';
export type Signal = 'Food' | 'Mate' | 'Kin' | 'Threat' | 'Light';
export type Smell = {
  level: number;
  ahead: number;
  right: number;
  up: number;
};
export type MouthAction = 'Eat' | 'Attack';
export type MotorCommand = {
  thrust: number;
  yaw: number;
  pitch: number;
  mouth: MouthAction | null;
  reproduce: boolean;
};

export type FoodKind = 'Plant' | 'Corpse';
export type Genome = unknown;
export type TraitValue = { name: string; value: number };

export type NeuronType = 'Sensory' | 'Inter' | 'Action';

export type LifecycleGenes = {
  scent: RgbColor;
  diet: number;
  body_mass: number;
  max_organism_age: number;
};

export const MOTORS = ['Thrust', 'Yaw', 'Pitch', 'Mouth', 'Reproduce'] as const;
export const SIGNALS = ['Food', 'Mate', 'Kin', 'Threat', 'Light'] as const;

export type SynapseEdge = {
  pre_neuron_id: NeuronId;
  post_neuron_id: NeuronId;
  weight: number;
  eligibility: number;
};

export type NeuronState = {
  neuron_id: NeuronId;
  neuron_type: NeuronType;
  bias: number;
  activation: number;
};

export type SensoryReceptor =
  | { receptor_type: 'Food' }
  | { receptor_type: 'Mate' }
  | { receptor_type: 'Kin' }
  | { receptor_type: 'Threat' }
  | { receptor_type: 'Light' }
  | { receptor_type: 'Course' }
  | { receptor_type: 'Taste' }
  | { receptor_type: 'Likeness' }
  | { receptor_type: 'Size' }
  | { receptor_type: 'Energy' }
  | { receptor_type: 'Fullness' }
  | { receptor_type: 'Health' }
  | { receptor_type: 'Pain' };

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
  bias: number;
  activation: number;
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

export type Act = {
  thrust: number;
  mouth: MouthAction | null;
  lure: Signal | null;
  pull: number;
  calling: boolean;
};

export type WorldOrganismState = Act & {
  id: OrganismId;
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
  color: RgbColor;
  diet: number;
  length: number;
};

export type ApiOrganismState = WorldOrganismState & {
  last_motors: MotorCommand;
  smells: [Smell, Smell, Smell, Smell, Smell];
  drives: [number, number, number, number, number, number, number, number, number, number];
  base_metabolic_cost: number;
  lifecycle: LifecycleGenes;
  gut: number;
  stamina: number;
  reserve: number;
  traits: TraitValue[];
  instincts: LiveInstinct[];
  network: BrainState | null;
  genome: Genome;
};

export type OrganismState = ApiOrganismState & {
  reproduction_ready: boolean;
};

export type FoodState = {
  id: ItemId;
  position: Position;
  energy: number;
  kind: FoodKind;
  color: RgbColor;
};

export type MetricsSnapshot = {
  turns: number;
  organisms: number;
  actions_applied_last_turn: number;
  consumptions_last_turn: number;
  predations_last_turn: number;
  total_consumptions: number;
  reproductions_last_turn: number;
  starvations_last_turn: number;
  sunburns_last_turn: number;
  age_deaths_last_turn: number;
};

export type Sunlight = { hour: number; brightness: number; surface: number; clarity: number; width: number };

export type WorldSnapshot = {
  turn: number;
  rng_seed: number;
  universe: string;
  width: number;
  organism_radius: number;
  food_radius: number;
  interaction_half_angle_deg: number;
  interaction_reach: number;
  motor_energy_cost: number;
  sunlight: Sunlight;
  vents: Position[];
  organisms: WorldOrganismState[];
  foods: FoodState[];
  metrics: MetricsSnapshot;
};

export type ApiNewWorldRequest = {
  name?: string;
  seed?: number;
  set?: string[];
  scale?: [number, number];
  threads?: number;
  report_every?: number;
  founder_genomes?: Genome[];
};

export type ApiStepRequest = { count: number };
export type ApiRunToRequest = { turn: number };

export type WorldResponse = {
  name: string;
  snapshot: WorldSnapshot;
};

export type FounderEntry = {
  genome: Genome;
  organism_id: OrganismId;
  generation: number;
  source_world: string;
  source_turn: number;
};

export type EntityId =
  | { entity_type: 'Organism'; id: OrganismId }
  | { entity_type: 'Item'; id: ItemId };

export type ReproductionEvent = {
  parent_id: OrganismId;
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
export type ItemDrift = { id: ItemId; to: Position };

export type ApiVitals = [
  id: OrganismId,
  energy: number,
  health: number,
  damage_taken_last_turn: number,
  plant_consumptions_count: number,
  prey_consumptions_count: number,
  reproductions_count: number,
  thrust: number,
  mouth: MouthAction | null,
  lure: Signal | null,
  pull: number,
  calling: boolean,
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
  food_drifts: ItemDrift[];
  food_energies: number[];
  sunlight: Sunlight;
  metrics: MetricsSnapshot;
};

export type Vitals = Act & Pick<WorldOrganismState,
  'id' | 'energy' | 'health' | 'damage_taken_last_turn' |
  'consumptions_count' | 'plant_consumptions_count' | 'prey_consumptions_count' |
  'reproductions_count'>;
export type TickDelta = Omit<ApiTickDelta, 'vitals'> & { vitals: Vitals[] };

export type ApiOrganismDetail = {
  turn: number;
  organism: ApiOrganismState;
  reproduction_ready: boolean;
};

export type OrganismDetail = Omit<ApiOrganismDetail, 'organism' | 'reproduction_ready'> & {
  organism: OrganismState;
};

export type ApiErrorData = {
  code: string;
  message: string;
};

export type ApiStreamFrame =
  | { type: 'StateSnapshot'; data: WorldSnapshot }
  | { type: 'TickDelta'; data: ApiTickDelta }
  | { type: 'OrganismDetail'; data: ApiOrganismDetail }
  | { type: 'Saved'; data: { turn: number } }
  | { type: 'Error'; data: ApiErrorData };

export type StreamFrame =
  | { type: 'TickDelta'; data: TickDelta }
  | { type: 'OrganismDetail'; data: OrganismDetail }
  | Extract<ApiStreamFrame, { type: 'StateSnapshot' | 'Saved' | 'Error' }>;

export type StreamControl =
  | { type: 'Pause' }
  | { type: 'Speed'; tps: number }
  | { type: 'Seen' }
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
  sunburn: number;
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

export type GenerationsView = {
  population: number;
  generation: GenerationDistribution;
  generation_time: number | null;
};

export type GenomeGeneStat = { group: string; stats: StatsSummary | null };

type GenomeDrift = {
  baseline_turn: number | null;
  drift: Record<string, number>;
};

export type GenomeView = Partial<GenomeDrift> & {
  population: number;
  genes: Record<string, GenomeGeneStat>;
};

export type LiveInstinct = { says: string; force: number };
export type SharedInstinct = { says: string; share: number; weight: number };
export type Species = {
  typical: OrganismId;
  hunts: boolean;
  living: number;
  scent: RgbColor;
  mass: number;
  depth: number;
  plants_per_100_turns: number;
  prey_per_100_turns: number;
  instincts: SharedInstinct[];
};
export type SpeciesView = { turn: number; living: number; species: Species[] };

export const SERIES_COLUMNS = [
  'population',
  'descendants',
  'food',
  'births',
  'deaths',
  'starvations',
  'sunburns',
  'age_deaths',
  'consumptions',
  'predations',
  'reproductions',
  'plant_meals',
  'prey_meals',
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
  'id', 'x', 'y', 'z', 'energy', 'health', 'max_health', 'age', 'generation',
  'consumptions', 'plant', 'prey', 'reproductions', 'neurons', 'synapses', 'diet',
  'body_mass', 'reproduction_ready', 'hue',
] as const;
export type FindField = (typeof FIND_FIELDS)[number];

export type FindRow = Record<string, number | boolean>;
export type FindResult = { matched: number; shown: number; rows: FindRow[] };
