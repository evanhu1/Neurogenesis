import { useState } from 'react';
import { int } from '../../ui/format';
import type { WorldController } from '../sim/hooks/useWorld';
import { BehaviorTab } from './BehaviorTab';
import { EcologyTab } from './EcologyTab';
import { EvolutionTab } from './EvolutionTab';
import { FindTab } from './FindTab';
import { Lineages } from './Lineages';

const tabs = ['Ecology', 'Behavior', 'Evolution', 'Find'] as const;

export function WorldPanel({ world, active }: { world: WorldController; active: boolean }) {
  const [tab, setTab] = useState<typeof tabs[number]>('Ecology');
  const read = { worldName: world.worldName, revision: world.revision, active };
  const note = world.isRunning && (
    <p className="text-mist">Reports are from the last save, turn {int(world.savedTurn)}. Pause to update them.</p>
  );
  return (
    <div className="flex h-full flex-col">
      <nav className="flex shrink-0 gap-1 px-4 pt-4" aria-label="World details">
        {tabs.map(name => (
          <button key={name} type="button" aria-pressed={tab === name} onClick={() => setTab(name)}
            className="h-9 rounded-md px-3 text-mist transition-colors hover:text-foam aria-pressed:bg-ledge aria-pressed:font-semibold aria-pressed:text-foam">
            {name}
          </button>
        ))}
      </nav>
      <div key={`${world.worldName}/${tab}`} className="min-h-0 flex-1 overflow-y-auto px-5 pb-8 pt-5">
        {tab !== 'Evolution' && note && <div className="mb-5">{note}</div>}
        {!world.snapshot ? <p className="text-mist">Open a world to see its details.</p> : <>
        {tab === 'Ecology' && <EcologyTab {...read} snapshot={world.snapshot} />}
        {tab === 'Behavior' && <BehaviorTab {...read} />}
        {tab === 'Evolution' && <EvolutionTab {...read} note={note} lineages={
          <Lineages history={world.speciesPopulationHistory} slots={world.lineageSlots} onSelect={world.focusLineage} />
        } />}
        {tab === 'Find' && <FindTab worldName={world.worldName} onSelect={world.focusOrganism} />}
        </>}
      </div>
    </div>
  );
}
