export type Vec3 = [x: number, y: number, z: number];

export type OrganismId = number;

export const CUES = ['WantPrey', 'WantScent'] as const;
export const CELLS = ['Cell1', 'Cell2', 'Cell3', 'Cell4'] as const;
export const SENSES = ['Prey', 'Scent', 'Always', ...CELLS] as const;
export const ACTIONS = [...CUES, 'Thrust', ...CELLS] as const;

export type Cue = (typeof CUES)[number];
type Sense = (typeof SENSES)[number];
export type Action = (typeof ACTIONS)[number];
export type Each<List extends readonly unknown[], Value> = { [Index in keyof List]: Value };

export type Link = { from: Sense; to: Action; weight: number };
export type Genome = {
  skin: Vec3;
  mouth: Vec3;
  nose: Vec3;
  weights: Each<typeof ACTIONS, Each<typeof SENSES, number>>;
};
export type TraitValue = { name: string; value: number };
export type LiveInstinct = { says: string; force: number };

export type Meals = {
  water: number;
  prey: number;
};

export type Act = {
  thrust: number;
  lure: Action | null;
  pull: number;
};

export type WorldOrganismState = Act & Meals & {
  id: OrganismId;
  position: Vec3;
  generation: number;
  age_turns: number;
  facing: Vec3;
  energy: number;
  wound: number;
  reproductions_count: number;
  skin: Vec3;
  mouth: Vec3;
};

export type ApiOrganismState = WorldOrganismState & {
  ripe: number;
  cues: Each<typeof CUES, Vec3>;
  senses: Each<typeof SENSES, number>;
  drives: Each<typeof ACTIONS, number>;
  traits: TraitValue[];
  instincts: LiveInstinct[];
  genome: Genome;
};

export type OrganismState = Omit<ApiOrganismState, 'cues' | 'senses' | 'drives'> & {
  cues: Record<Cue, Vec3>;
  senses: Record<Sense, number>;
  drives: Record<Action, number>;
  links: Link[];
};

export type WorldSnapshot = {
  turn: number;
  rng_seed: number;
  width: number;
  organism_radius: number;
  organisms: WorldOrganismState[];
};

export type ApiNewWorldRequest = {
  name?: string;
  seed?: number;
  set?: string[];
  threads?: number;
  report_every?: number;
  founder_genomes?: Genome[];
};

export type ApiStepRequest = { count: number };

export type WorldResponse = {
  name: string;
  snapshot: WorldSnapshot;
  killed: OrganismId[];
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
  position: Vec3,
  facing: Vec3,
  energy: number,
  wound: number,
  water: number,
  prey: number,
  reproductions_count: number,
  thrust: number,
  lure: Action | null,
  pull: number,
];

export type ApiTickDelta = {
  turn: number;
  vitals: ApiVitals[];
  spawned: WorldOrganismState[];
  killed: OrganismId[];
};

export type Vitals = Omit<WorldOrganismState, 'generation' | 'age_turns' | 'skin' | 'mouth'>;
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
  water: number;
  prey: number;
  kills: number;
  births: number;
  deaths: number;
  survival_eligible: number;
  survived: number;
};

type Outcomes = {
  counts: Counts;
  water_rate: number | null;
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
  births_per_tick: number;
  deaths_per_tick: number;
  drunk_per_tick: number;
  bitten_per_tick: number;
  deaths_by_cause: Deaths;
  carrying_capacity_est: number;
};

type Census = {
  turn: number;
  population: number;
  descendants: number;
  energy: number;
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
  skin: Vec3;
  mouth: Vec3;
  nose: Vec3;
  energy: number;
  diet: Meals;
  prey: OrganismId[];
  known: OrganismId[];
  instincts: SharedInstinct[];
};
export type SpeciesView = { turn: number; living: number; species: Species[] };

export const FIND_FIELDS = [
  'id', 'x', 'y', 'z', 'energy', 'age', 'generation', 'water', 'prey', 'offspring', 'thrust',
] as const;
export type FindField = (typeof FIND_FIELDS)[number];

export type FindRow = Record<string, number>;
export type FindResult = { matched: number; shown: number; rows: FindRow[] };
