import type { FounderEntry, OrganismState } from '../../types';

const STORAGE_KEY = 'neurogenesis.3d.selected-founders.v4';
export const MAX_FOUNDERS = 32;

export function loadFounders(): FounderEntry[] {
  try {
    const entries = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '[]');
    if (!Array.isArray(entries)) return [];
    return entries.filter(entry =>
      typeof entry?.genome?.topology?.recurrent_inputs === 'boolean' &&
      Array.isArray(entry.genome.topology.visual_receptors) &&
      Number.isFinite(entry.genome.lifecycle?.body_mass) &&
      Array.isArray(entry.genome.brain?.inter) &&
      Array.isArray(entry.genome.brain.edges) &&
      Array.isArray(entry.genome.brain.action_biases) &&
      entry.genome.brain.action_biases.length === 5 &&
      typeof entry.source_world === 'string' &&
      Number.isSafeInteger(entry.source_turn) &&
      Number.isSafeInteger(entry.organism_id) &&
      Number.isSafeInteger(entry.generation),
    ).slice(0, MAX_FOUNDERS);
  } catch {
    return [];
  }
}

export function storeFounders(entries: FounderEntry[]) {
  if (entries.length) localStorage.setItem(STORAGE_KEY, JSON.stringify(entries));
  else localStorage.removeItem(STORAGE_KEY);
}

export function founderStatus(
  entries: FounderEntry[],
  selected: OrganismState | null,
  disabled: boolean,
) {
  const full = entries.length >= MAX_FOUNDERS;
  if (disabled || !selected) return { full, saved: false, canSave: false };
  const key = JSON.stringify(selected.genome);
  const saved = entries.some(entry => JSON.stringify(entry.genome) === key);
  return { full, saved, canSave: !saved && !full };
}
