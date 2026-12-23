import { useEffect, useRef, useState } from 'react';
import { SCENES, type Scene } from '../../ui/scenes';
import type { WorldController } from '../sim/hooks/useWorld';

const STAY_MS = 12_000;
const SPEAK_MS = 6_000;

export function useTour({ snapshot, epitaph, focusedOrganismId, isAlive, focusOrganism }: WorldController) {
  const [touring, setTouring] = useState(false);
  const [scene, setScene] = useState<Scene | null>(null);
  const [spoken, setSpoken] = useState(false);
  const reel = useRef({ since: 0, next: 0 });

  useEffect(() => {
    if (!touring || !snapshot || epitaph) return;
    const { since, next } = reel.current;
    const shown = performance.now() - since;
    if (scene && focusedOrganismId === scene.star && shown < STAY_MS) {
      setSpoken(shown > SPEAK_MS);
      return;
    }
    for (let i = next; i < next + SCENES.length; i++) {
      const found = SCENES[i % SCENES.length](snapshot);
      if (!found || found.star === scene?.star || !isAlive(found.star)) continue;
      reel.current = { since: performance.now(), next: i + 1 };
      setScene(found);
      setSpoken(false);
      focusOrganism(found.star);
      return;
    }
  }, [touring, snapshot, epitaph, scene, focusedOrganismId, isAlive, focusOrganism]);

  const caption = touring && !spoken && scene?.star === focusedOrganismId ? scene.says : null;
  return { touring, setTouring, caption };
}
