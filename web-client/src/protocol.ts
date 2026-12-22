// Normalize at the network boundary. Vec3 and quaternion tuples use the same
// ordering in Serde and Three.js. Derived metrics, focused details and packed live vitals
// need conversion.
import type {
  ApiMetricsSnapshot,
  ApiStreamFrame,
  ApiTickDelta,
  ApiOrganismDetail,
  OrganismDetail,
  ApiWorldResponse,
  ApiWorldSnapshot,
  MetricsSnapshot,
  StreamFrame,
  TickDelta,
  WorldOrganismState,
  WorldResponse,
  WorldSnapshot,
} from './types';

export function normalizeMetrics(
  metrics: ApiMetricsSnapshot,
  organisms: WorldOrganismState[],
): MetricsSnapshot {
  const species_counts: Record<string, number> = {};
  for (const { species_id } of organisms) {
    species_counts[species_id] = (species_counts[species_id] ?? 0) + 1;
  }
  return { ...metrics, species_counts };
}

export function normalizeWorldSnapshot(snapshot: ApiWorldSnapshot): WorldSnapshot {
  return { ...snapshot, metrics: normalizeMetrics(snapshot.metrics, snapshot.organisms) };
}

export function normalizeOrganismDetail(detail: ApiOrganismDetail): OrganismDetail {
  const { organism, reproduction_ready, ...rest } = detail;
  return { ...rest, organism: { ...organism, reproduction_ready } };
}

export function normalizeWorldResponse(response: ApiWorldResponse): WorldResponse {
  return { name: response.name, snapshot: normalizeWorldSnapshot(response.snapshot) };
}

export function normalizeTickDelta(delta: ApiTickDelta): TickDelta {
  const vitals = delta.vitals.map(
    ([id, energy, health, damage, plants, prey, offspring]) => ({
      id, energy, health,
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
    case 'StateSnapshot': return { type: frame.type, data: normalizeWorldSnapshot(frame.data) };
    case 'TickDelta': return { type: frame.type, data: normalizeTickDelta(frame.data) };
    case 'OrganismDetail': return { type: frame.type, data: normalizeOrganismDetail(frame.data) };
    default: return frame;
  }
}
