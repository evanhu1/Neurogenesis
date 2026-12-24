export type Position = [x: number, y: number, z: number];
export type Orientation = [x: number, y: number, z: number, w: number];
export type Way = [right: number, up: number];

export type OrganismId = number;
export type ItemId = number;

export type RgbColor = {
  r: number;
  g: number;
  b: number;
};

export const CUES = ['WantRed', 'WantGreen', 'WantBlue', 'WantNear'] as const;
export const CELLS = ['Cell1', 'Cell2', 'Cell3', 'Cell4'] as const;
export const SENSES = ['Prey', 'Danger', 'Always', ...CELLS] as const;
export const ACTIONS = [...CUES, 'Thrust', 'Grow', 'Skin', 'Mouth', ...CELLS] as const;

export type Cue = (typeof CUES)[number];
export type Cell = (typeof CELLS)[number];
export type Sense = (typeof SENSES)[number];
export type Action = (typeof ACTIONS)[number];
export type Each<List extends readonly unknown[], Value> = { [Index in keyof List]: Value };

export type Motors = {
  thrust: number;
  turn: Way;
  ripe: number;
  skin: number;
  mouth: number;
};

export type Link = { from: Sense; to: Action; weight: number };
export type Genome = { links: Link[] };
export type TraitValue = { name: string; value: number };
export type LiveInstinct = { says: string; force: number };

export type Meals = {
  plankton: number;
  remains: number;
  prey: number;
};

export type Act = {
  scent: number;
  mouth: number;
  thrust: number;
  lure: Action | null;
  pull: number;
};

export type WorldOrganismState = Act & Meals & {
  id: OrganismId;
  position: Position;
  generation: number;
  age_turns: number;
  facing: Orientation;
  energy: number;
  bitten: number;
  reproductions_count: number;
};

export type ApiOrganismState = WorldOrganismState & {
  motors: Motors;
  cues: Each<typeof CUES, Way>;
  senses: Each<typeof SENSES, number>;
  drives: Each<typeof ACTIONS, number>;
  traits: TraitValue[];
  instincts: LiveInstinct[];
  genome: Genome;
};

export type OrganismState = Omit<ApiOrganismState, 'cues' | 'senses' | 'drives'> & {
  cues: Record<Cue, Way>;
  senses: Record<Sense, number>;
  drives: Record<Action, number>;
};

export type FoodKind = 'Plankton' | 'Remains';

export type FoodState = {
  id: ItemId;
  position: Position;
  energy: number;
  kind: FoodKind;
  color: RgbColor;
};

export type WorldSnapshot = {
  turn: number;
  rng_seed: number;
  width: number;
  organism_radius: number;
  food_radius: number;
  organisms: WorldOrganismState[];
  foods: FoodState[];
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

export type ApiVitals = [
  id: OrganismId,
  position: Position,
  facing: Orientation,
  energy: number,
  bitten: number,
  plankton: number,
  remains: number,
  prey: number,
  reproductions_count: number,
  scent: number,
  mouth: number,
  thrust: number,
  lure: Action | null,
  pull: number,
];

export type ApiTickDelta = {
  turn: number;
  vitals: ApiVitals[];
  spawned: WorldOrganismState[];
  food_removed: ItemId[];
  food_spawned: FoodState[];
  food_energies: number[];
};

export type Vitals = Omit<WorldOrganismState, 'generation' | 'age_turns'>;
export type TickDelta = Omit<ApiTickDelta, 'vitals'> & { vitals: Vitals[] };

export type ApiOrganismDetail = {
  turn: number;
  organism: ApiOrganismState;
};

export type OrganismDetail = { turn: number; organism: OrganismState };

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
  plankton: number;
  remains: number;
  prey: number;
  kills: number;
  births: number;
  deaths: number;
  survival_eligible: number;
  survived: number;
};

type Outcomes = {
  counts: Counts;
  plankton_rate: number | null;
  remains_rate: number | null;
  prey_rate: number | null;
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
  predation: number;
};

export type EcoTrajectory = {
  ticks: number;
  population_series: number[];
  food_series: number[];
  births_per_tick: number;
  deaths_per_tick: number;
  meals_per_tick: number;
  deaths_by_cause: Deaths;
  carrying_capacity_est: number;
};

type Food = { plankton: number; remains: number; total_energy: number };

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

export type SharedInstinct = { says: string; share: number; weight: number };
export type Species = {
  typical: OrganismId;
  living: number;
  scent: number;
  mouth: number;
  energy: number;
  diet: Meals;
  prey: OrganismId[];
  instincts: SharedInstinct[];
};
export type SpeciesView = { turn: number; living: number; species: Species[] };

export const FIND_FIELDS = [
  'id', 'x', 'y', 'z', 'energy', 'age', 'generation', 'plankton', 'remains', 'prey', 'offspring', 'scent', 'mouth',
] as const;
export type FindField = (typeof FIND_FIELDS)[number];

export type FindRow = Record<string, number>;
export type FindResult = { matched: number; shown: number; rows: FindRow[] };
