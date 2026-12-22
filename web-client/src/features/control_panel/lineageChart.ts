import type { SpeciesId } from '../../types';
import type { SpeciesPopulationPoint } from '../sim/history';

const MAX_DISPLAY_POINTS = 300;
export const MAX_VISIBLE_SPECIES = 10;

function peakCount(point: SpeciesPopulationPoint) {
  let peak = 0;
  for (const id in point.speciesCounts) {
    peak = Math.max(peak, point.speciesCounts[id]);
  }
  return peak;
}

function sampleHistory(history: readonly SpeciesPopulationPoint[]) {
  if (history.length <= MAX_DISPLAY_POINTS) return history;

  const middle = history.length - 2;
  const buckets = Math.floor((MAX_DISPLAY_POINTS - 2) / 2);
  const samples = [history[0]];
  let start = 1;
  for (let bucket = 1; bucket <= buckets; bucket++) {
    const end = 1 + Math.floor(bucket * middle / buckets);
    let min = start;
    let max = start;
    let low = peakCount(history[start]);
    let high = low;
    for (let i = start + 1; i < end; i++) {
      const peak = peakCount(history[i]);
      if (peak < low) {
        low = peak;
        min = i;
      }
      if (peak > high) {
        high = peak;
        max = i;
      }
    }
    samples.push(history[Math.min(min, max)]);
    if (min !== max) samples.push(history[Math.max(min, max)]);
    start = end;
  }
  samples.push(history[history.length - 1]);
  return samples;
}

function visibleLineages(
  counts: SpeciesPopulationPoint['speciesCounts'],
  pinned: readonly SpeciesId[],
  focused: SpeciesId | null,
) {
  const visible = new Set<SpeciesId>();
  if (focused !== null) visible.add(focused);
  for (const id of pinned) {
    if (counts[id] > 0) visible.add(id);
    if (visible.size === MAX_VISIBLE_SPECIES) return visible;
  }
  const ranked = Object.entries(counts)
    .filter(([, count]) => count > 0)
    .sort(([a, countA], [b, countB]) => countB - countA || Number(a) - Number(b));
  for (const [id] of ranked) {
    visible.add(Number(id));
    if (visible.size === MAX_VISIBLE_SPECIES) break;
  }
  return visible;
}

export function lineageChart(
  history: readonly SpeciesPopulationPoint[],
  pinned: readonly SpeciesId[],
  focused: SpeciesId | null,
) {
  const latest = history.at(-1);
  if (!latest) return null;
  const visible = visibleLineages(latest.speciesCounts, pinned, focused);
  if (!visible.size) return null;

  const samples = sampleHistory(history);
  let maxCount = 1;
  const series = Array.from(visible, id => {
    const counts = samples.map(point => {
      const count = point.speciesCounts[id] ?? 0;
      maxCount = Math.max(maxCount, count);
      return count;
    });
    return { id, counts, latestCount: counts[counts.length - 1] };
  });
  return { samples, series, maxCount, turnStart: history[0].turn, turnEnd: latest.turn };
}
