import {
  ACTIONS,
  CUES,
  SENSES,
  type ApiOrganismDetail,
  type ApiStreamFrame,
  type ApiTickDelta,
  type Each,
  type OrganismDetail,
  type StreamFrame,
  type TickDelta,
} from './types';

function named<List extends readonly string[], Value>(names: List, values: Each<List, Value> & readonly Value[]) {
  return Object.fromEntries(names.map((name, i) => [name, values[i]])) as Record<List[number], Value>;
}

export function normalizeOrganismDetail({ turn, organism }: ApiOrganismDetail): OrganismDetail {
  const cues = named(CUES, organism.cues);
  const senses = named(SENSES, organism.senses);
  const drives = named(ACTIONS, organism.drives);
  return { turn, organism: { ...organism, cues, senses, drives } };
}

function normalizeTickDelta(delta: ApiTickDelta): TickDelta {
  const vitals = delta.vitals.map(([
    id, position, facing, energy, bitten, plankton, remains, prey, reproductions_count, scent, mouth, thrust, lure, pull,
  ]) => ({
    id, position, facing, energy, bitten, plankton, remains, prey, reproductions_count, scent, mouth, thrust, lure, pull,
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
