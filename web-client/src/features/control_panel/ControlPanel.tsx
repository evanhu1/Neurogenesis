import { useCallback, useRef } from 'react';
import { SectionLabel } from '../../presentation';
import type { SpeciesId } from '../../types';
import type { WorldController } from '../sim/hooks/useWorld';
import { FounderPoolPanel } from './FounderPoolPanel';
import { SessionOverviewPanel } from './SessionOverviewPanel';
import { SimulationControlsPanel } from './SimulationControlsPanel';
import { SpeciesPopulationChart } from './SpeciesPopulationChart';

type ControlPanelProps = {
  world: WorldController;
};

export function ControlPanel({ world }: ControlPanelProps) {
  const { snapshot, focusOrganism } = world;
  const speciesCycleRef = useRef<{ speciesId: SpeciesId; index: number } | null>(null);

  const onSpeciesClick = useCallback(
    (speciesId: SpeciesId) => {
      if (!snapshot) return;
      const candidates = snapshot.organisms
        .filter((organism) => organism.species_id === speciesId);
      if (candidates.length === 0) return;

      const previous = speciesCycleRef.current;
      const index =
        previous && previous.speciesId === speciesId ? (previous.index + 1) % candidates.length : 0;

      speciesCycleRef.current = { speciesId, index };
      focusOrganism(candidates[index].id);
    },
    [focusOrganism, snapshot],
  );

  return (
    <aside className="h-full overflow-auto rounded-2xl border border-line bg-panel/90 p-3.5 shadow-panel backdrop-blur">
      <SessionOverviewPanel snapshot={snapshot} isRunning={world.isRunning} />

      <SimulationControlsPanel world={world} />

      <div className="mt-4 border-t border-line pt-4">
        <SectionLabel>Founder lineages</SectionLabel>
        <SpeciesPopulationChart
          key={world.worldName}
          history={world.speciesPopulationHistory}
          focusedSpeciesId={world.focusedOrganism?.species_id ?? null}
          onSpeciesClick={onSpeciesClick}
        />
      </div>

      {world.errorText ? (
        <div className="mt-3 rounded-lg border border-rose-500/20 bg-rose-500/10 px-2.5 py-1.5 font-mono text-[11px] text-rose-800">
          {world.errorText}
        </div>
      ) : null}

      <FounderPoolPanel
        entries={world.founderPool}
        selected={world.focusedOrganism}
        onSave={world.saveFounder}
        disabled={!world.snapshot || world.activity !== 'idle'}
        onDeleteEntry={world.deleteFounderEntry}
        onClearAll={world.clearFounderPool}
      />
    </aside>
  );
}
