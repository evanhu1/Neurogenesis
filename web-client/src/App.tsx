import { useEffect } from 'react';
import { Deck } from './features/deck/Deck';
import { OrganismPanel } from './features/organism/OrganismPanel';
import { WorldPanel } from './features/panel/WorldPanel';
import { useWorld } from './features/sim/hooks/useWorld';
import { WorldMenu } from './features/worlds/WorldMenu';
import { WorldView } from './features/world/WorldView';

export default function App() {
  const world = useWorld();
  const { toggleRun, step } = world;
  const selected = world.focusedOrganismId != null;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.target instanceof Element && e.target.closest('button, input, select, textarea, summary, dialog')) return;
      if (e.key === ' ') { e.preventDefault(); if (!e.repeat) toggleRun(); }
      if (e.key === 'ArrowRight') step(1);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [toggleRun, step]);

  return (
    <div className="grid h-dvh min-w-[1200px] grid-cols-[minmax(0,1fr)_392px] grid-rows-[minmax(0,1fr)_auto] 2xl:grid-cols-[minmax(0,1fr)_440px]">
      <main className="relative min-h-0 bg-space">
        <WorldView world={world} />
        <div className="absolute left-4 top-4"><WorldMenu world={world} /></div>
      </main>
      <aside className="row-span-2 min-h-0">
        <div className={selected ? 'hidden' : 'h-full'}><WorldPanel world={world} active={!selected} /></div>
        {selected && <OrganismPanel key={world.focusedOrganismId} world={world} />}
      </aside>
      <Deck world={world} />
    </div>
  );
}
