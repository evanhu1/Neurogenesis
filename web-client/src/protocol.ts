import type {
  ApiStreamFrame,
  ApiTickDelta,
  ApiOrganismDetail,
  OrganismDetail,
  StreamFrame,
  TickDelta,
} from './types';

export function normalizeOrganismDetail(detail: ApiOrganismDetail): OrganismDetail {
  const { turn, organism, reproduction_ready } = detail;
  return { turn, organism: { ...organism, reproduction_ready } };
}

export function normalizeTickDelta(delta: ApiTickDelta): TickDelta {
  const vitals = delta.vitals.map(
    ([id, position, facing, energy, health, damage, plants, prey, offspring, thrust, mouth, lure, pull, calling]) => ({
      id, position, facing, energy, health, thrust, mouth, lure, pull, calling,
      damage_taken_last_turn: damage,
      consumptions_count: plants + prey,
      plant_consumptions_count: plants,
      prey_consumptions_count: prey,
      reproductions_count: offspring,
    }),
  );
  return { ...delta, vitals };
}

export function normalizeStreamFrame(frame: ApiStreamFrame): StreamFrame {
  switch (frame.type) {
    case 'TickDelta': return { type: frame.type, data: normalizeTickDelta(frame.data) };
    case 'OrganismDetail': return { type: frame.type, data: normalizeOrganismDetail(frame.data) };
    default: return frame;
  }
}
