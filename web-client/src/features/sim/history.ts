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
