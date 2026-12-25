import {
  ACTIONS,
  CUES,
  SENSES,
  type ApiOrganismDetail,
  type ApiStreamFrame,
  type ApiTickDelta,
  type Each,
  type Genome,
  type Link,
  type OrganismDetail,
  type StreamFrame,
  type TickDelta,
} from './types';

function named<List extends readonly string[], Value>(names: List, values: Each<List, Value> & readonly Value[]) {
  return Object.fromEntries(names.map((name, i) => [name, values[i]])) as Record<List[number], Value>;
}

function linksOf({ weights }: Genome): Link[] {
  return ACTIONS.flatMap((to, row) => SENSES.map((from, column) => ({ from, to, weight: weights[row][column] })))
    .filter(({ weight }) => weight !== 0);
}

export function normalizeOrganismDetail({ turn, organism }: ApiOrganismDetail): OrganismDetail {
  const cues = named(CUES, organism.cues);
  const senses = named(SENSES, organism.senses);
  const drives = named(ACTIONS, organism.drives);
  return { turn, organism: { ...organism, cues, senses, drives, links: linksOf(organism.genome) } };
}

function normalizeTickDelta(delta: ApiTickDelta): TickDelta {
  const vitals = delta.vitals.map(([
    id, position, facing, energy, wound, water, prey, reproductions_count, thrust, lure, pull,
  ]) => ({
    id, position, facing, energy, wound, water, prey, reproductions_count, thrust, lure, pull,
  }));
  return { ...delta, vitals };
}

export function normalizeStreamFrame(frame: ApiStreamFrame): StreamFrame {
  switch (frame.type) {
    case 'TickDelta': return { type: frame.type, data: normalizeTickDelta(frame.data) };
    case 'OrganismDetail': return { type: frame.type, data: normalizeOrganismDetail(frame.data) };
    default: return frame;
  }
}
