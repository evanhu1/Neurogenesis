import type { Act, Signal, WorldOrganismState } from '../types';

export const INTENTS = {
  graze: { label: 'Following food', color: '#8fdb6e' },
  hunt: { label: 'Hunting', color: '#ff6a45' },
  flee: { label: 'Fleeing', color: '#ffe58f' },
  court: { label: 'Seeking a mate', color: '#ff8fc8' },
  gather: { label: 'Joining others', color: '#c79bff' },
  spread: { label: 'Keeping apart', color: '#6f8fd6' },
  light: { label: 'Swimming by light', color: '#a8e4ff' },
  roam: { label: 'Roaming', color: '#6b7683' },
} as const;

export type Intent = keyof typeof INTENTS;

export const SIGNAL_COLORS: Record<Signal, string> = {
  Food: '#8fdb6e',
  Mate: '#ff8fc8',
  Kin: '#c79bff',
  Threat: '#ff6a45',
  Light: '#ffe58f',
};

export function isHunter({ diet }: Pick<WorldOrganismState, 'diet'>) {
  return diet > 0.5;
}

export function intentOf(o: Act & Pick<WorldOrganismState, 'diet'>): Intent {
  const toward = o.pull > 0;
  switch (o.lure) {
    case 'Food': return !toward ? 'roam' : isHunter(o) ? 'hunt' : 'graze';
    case 'Mate': return toward ? 'court' : 'spread';
    case 'Kin': return toward ? 'gather' : 'spread';
    case 'Threat': return toward ? 'hunt' : 'flee';
    case 'Light': return 'light';
    case null: return 'roam';
  }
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
