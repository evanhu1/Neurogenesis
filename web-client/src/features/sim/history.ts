import type { WorldSnapshot } from '../../types';

const MAX_SPECIES_HISTORY_POINTS = 2048;

export type SpeciesPopulationPoint = {
  turn: number;
  speciesCounts: Readonly<Record<string, number>>;
};

function speciesCountsEqual(a: Record<string, number>, b: Record<string, number>) {
  const keys = Object.keys(a);
  return keys.length === Object.keys(b).length && keys.every(key => a[key] === b[key]);
}

export function addSample(history: SpeciesPopulationPoint[], snapshot: WorldSnapshot) {
  const point = { turn: snapshot.turn, speciesCounts: snapshot.metrics.species_counts };
  const previous = history.at(-1);
  if (!previous || point.turn < previous.turn) return [point];
  if (point.turn === previous.turn) {
    if (speciesCountsEqual(previous.speciesCounts, point.speciesCounts)) return history;
    return [...history.slice(0, -1), point];
  }
  const next = history.length >= MAX_SPECIES_HISTORY_POINTS
    ? history.slice(1 - MAX_SPECIES_HISTORY_POINTS)
    : history.slice();
  next.push(point);
  return next;
}

export const LINEAGE_SLOTS = 8;
const MIN_SHARE = 0.02;
const TAKEOVER_RATIO = 1.25;

export type LineageSlots = Readonly<Record<string, number>>;

export function assignLineageSlots(slots: LineageSlots, counts: Readonly<Record<string, number>>): LineageSlots {
  let total = 0;
  for (const id in counts) total += counts[id];
  const leaders = Object.keys(counts)
    .sort((a, b) => counts[b] - counts[a] || Number(a) - Number(b))
    .slice(0, LINEAGE_SLOTS)
    .filter(id => counts[id] >= total * MIN_SHARE);
  const next = { ...slots };
  let changed = false;
  for (const id of leaders) {
    if (id in next) continue;
    const taken = new Set(Object.values(next));
    let slot = Array.from({ length: LINEAGE_SLOTS }, (_, i) => i).find(i => !taken.has(i));
    if (slot === undefined) {
      const weakest = Object.keys(next)
        .reduce((a, b) => (counts[b] ?? 0) < (counts[a] ?? 0) ? b : a);
      if (counts[id] < (counts[weakest] ?? 0) * TAKEOVER_RATIO) continue;
      slot = next[weakest];
      delete next[weakest];
    }
    next[id] = slot;
    changed = true;
  }
  return changed ? next : slots;
}
