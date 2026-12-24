import type { Act, Meals, WorldOrganismState } from '../types';

export const INTENTS = {
  chase: { label: 'Chasing prey', color: '#ff6a45' },
  flee: { label: 'Fleeing a scent', color: '#ffe58f' },
  spurn: { label: 'Shunning prey', color: '#6f8fd6' },
  follow: { label: 'Following a scent', color: '#8fdb6e' },
  roam: { label: 'Roaming', color: '#6b7683' },
} as const;

export type Intent = keyof typeof INTENTS;

const MOSTLY = 0.8;

export function intentOf({ lure, pull }: Act): Intent {
  if (!lure) return 'roam';
  if (lure === 'WantPrey') return pull > 0 ? 'chase' : 'spurn';
  return pull > 0 ? 'follow' : 'flee';
}

export function livingOf({ water, prey }: Meals) {
  const all = water + prey;
  if (water >= MOSTLY * all) return 'Drinker';
  return prey >= MOSTLY * all ? 'Hunter' : 'Omnivore';
}

export function nameOf(o: WorldOrganismState) {
  return `${livingOf(o)} ${o.id}`;
}

export function harm({ wound, energy }: WorldOrganismState) {
  return wound / (wound + energy);
}

export type Company = { count: number; best: WorldOrganismState };

export function byIntent(organisms: WorldOrganismState[]) {
  const company = new Map<Intent, Company>();
  const zeal = (o: WorldOrganismState) => Math.abs(o.pull) * (0.2 + o.thrust);
  for (const o of organisms) {
    const intent = intentOf(o);
    const group = company.get(intent);
    if (!group) company.set(intent, { count: 1, best: o });
    else {
      group.count++;
      if (zeal(o) > zeal(group.best)) group.best = o;
    }
  }
  return company;
}
