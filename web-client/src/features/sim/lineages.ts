import type { LineageTrajectory } from '../../types';

export const LINEAGE_SLOTS = 8;
const MIN_SHARE = 0.02;
const TAKEOVER_RATIO = 1.25;

export type LineageSlots = Readonly<Record<string, number>>;

export function assignLineageSlots(
  slots: LineageSlots,
  counts: Readonly<Record<string, number>>,
  population: number,
): LineageSlots {
  const leaders = Object.keys(counts)
    .sort((a, b) => counts[b] - counts[a] || Number(a) - Number(b))
    .slice(0, LINEAGE_SLOTS)
    .filter(id => counts[id] >= population * MIN_SHARE);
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

export function replayLineageSlots({ turns, population, series }: LineageTrajectory): LineageSlots {
  let slots: LineageSlots = {};
  turns.forEach((_, i) => {
    const counts: Record<string, number> = {};
    for (const { species_id, counts: history } of series) {
      if (history[i]) counts[species_id] = history[i];
    }
    slots = assignLineageSlots(slots, counts, population[i]);
  });
  return slots;
}
