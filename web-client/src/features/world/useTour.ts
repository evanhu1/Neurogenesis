import { useEffect, useRef, useState } from 'react';
import { byIntent, type Intent } from '../../ui/intent';
import type { WorldController } from '../sim/hooks/useWorld';

const STOPS: Intent[] = ['hunt', 'flee', 'court', 'graze', 'gather', 'light', 'spread'];
const STAY_MS = 12_000;

export function useTour({ snapshot, focusedOrganismId, isAlive, focusOrganism }: WorldController) {
  const [touring, setTouring] = useState(false);
  const stop = useRef({ id: -1, since: 0, next: 0 });

  useEffect(() => {
    if (!touring || !snapshot) return;
    const { id, since, next } = stop.current;
    if (focusedOrganismId === id && performance.now() - since < STAY_MS) return;
    const company = byIntent(snapshot.organisms);
    for (let i = next; i < next + STOPS.length; i++) {
      const star = company.get(STOPS[i % STOPS.length])?.best;
      if (!star || star.id === id || !isAlive(star.id)) continue;
      stop.current = { id: star.id, since: performance.now(), next: i + 1 };
      focusOrganism(star.id);
      return;
    }
  }, [touring, snapshot, focusedOrganismId, isAlive, focusOrganism]);

  return [touring, setTouring] as const;
}
