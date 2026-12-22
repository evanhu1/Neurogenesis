import type { WorldOrganismState, WorldSnapshot } from '../../types';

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

export function lineageColorsOf(organisms: readonly WorldOrganismState[]): Record<string, string> {
  const sums = new Map<number, [red: number, green: number, blue: number, count: number]>();
  for (const { species_id, visual } of organisms) {
    const sum = sums.get(species_id) ?? [0, 0, 0, 0];
    sum[0] += visual.r;
    sum[1] += visual.g;
    sum[2] += visual.b;
    sum[3]++;
    sums.set(species_id, sum);
  }
  const colors: Record<string, string> = {};
  for (const [id, [red, green, blue, count]] of sums) {
    const encode = (sum: number) => Math.round(255 * (0.12 + 0.88 * (sum / count) ** (1 / 2.2)));
    colors[id] = `rgb(${encode(red)} ${encode(green)} ${encode(blue)})`;
  }
  return colors;
}
