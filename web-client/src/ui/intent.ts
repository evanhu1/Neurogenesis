import type { Act, Meals, WorldOrganismState } from '../types';

export const INTENTS = {
  follow: { label: 'Following a scent', color: '#8fdb6e' },
  avoid: { label: 'Avoiding a scent', color: '#6f8fd6' },
  approach: { label: 'Approaching its neighbor', color: '#ff6a45' },
  shun: { label: 'Shunning its neighbor', color: '#ffe58f' },
  roam: { label: 'Roaming', color: '#6b7683' },
} as const;

export type Intent = keyof typeof INTENTS;

export function intentOf({ lure, pull }: Act): Intent {
  if (!lure) return 'roam';
  if (lure === 'WantNear') return pull > 0 ? 'approach' : 'shun';
  return pull > 0 ? 'follow' : 'avoid';
}

export function livingOf({ plankton, remains, prey }: Meals) {
  if (plankton >= Math.max(remains, prey)) return 'Grazer';
  return prey >= remains ? 'Hunter' : 'Scavenger';
}

export function nameOf(o: WorldOrganismState) {
  return `${livingOf(o)} ${o.id}`;
}

export function wound({ bitten, energy }: WorldOrganismState) {
  return bitten / (bitten + energy);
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
