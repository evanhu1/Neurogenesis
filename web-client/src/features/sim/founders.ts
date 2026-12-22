import type { FounderEntry, OrganismGenome } from '../../types';

const STORAGE_KEY = 'neurogenesis.3d.selected-founders.v1';
export const MAX_FOUNDERS = 32;

export function loadFounders(): FounderEntry[] {
  try {
    const entries = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? '[]');
    if (!Array.isArray(entries)) return [];
    return entries.filter(entry =>
      typeof entry?.genome?.topology?.recurrent_inputs === 'boolean' &&
      Number.isFinite(entry.genome.lifecycle?.body_mass) &&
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

// Compare inherited genes only. Learned weights belong to the living brain.
export function hasFounder(entries: FounderEntry[], genome: OrganismGenome) {
  const key = JSON.stringify(genome);
  return entries.some(entry => JSON.stringify(entry.genome) === key);
}
