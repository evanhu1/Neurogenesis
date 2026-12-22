// The research cockpit: the right-hand column. A tab strip over the shared read
// surface the agent's CLI uses — organism inspector plus scorecard / ecology /
// lineage / genome / timeseries / find. Read tabs reflect the world file's
// last-persisted state (they refetch when the file is saved, i.e. on
// create / step / pause), with a manual refresh and an "as of turn N" marker.

import { useEffect, useRef, useState } from 'react';
import type { WorldController } from '../sim/hooks/useWorld';
import { InspectorContent } from '../inspector_panel/InspectorPanel';
import { EcologyTab, FindTab, GenomeTab, LineageTab, ScorecardTab, SeriesTab } from './tabs';

type TabId = 'inspect' | 'scorecard' | 'ecology' | 'lineage' | 'genome' | 'series' | 'find';

const TABS: { id: TabId; label: string }[] = [
  { id: 'ecology', label: 'Ecology' },
  { id: 'inspect', label: 'Inspect' },
  { id: 'lineage', label: 'Lineage' },
  { id: 'genome', label: 'Genome' },
  { id: 'scorecard', label: 'Scorecard' },
  { id: 'series', label: 'Series' },
  { id: 'find', label: 'Find' },
];

export function CockpitPanel({ world }: { world: WorldController }) {
  const [tab, setTab] = useState<TabId>('ecology');
  const [manualNonce, setManualNonce] = useState(0);
  const readRevision = world.revision + manualNonce;

  // Jump to the inspector when an organism is newly selected (e.g. canvas click
  // or a find-row click).
  const prevFocusRef = useRef<number | null>(null);
  useEffect(() => {
    if (world.focusedOrganismId != null && world.focusedOrganismId !== prevFocusRef.current) {
      setTab('inspect');
    }
    prevFocusRef.current = world.focusedOrganismId;
  }, [world.focusedOrganismId]);

  const tabProps = { worldName: world.worldName, revision: readRevision, active: true };

  return (
    <aside className="flex h-full flex-col overflow-hidden rounded-2xl border border-line bg-panel/90 shadow-panel backdrop-blur">
      <header className="shrink-0 border-b border-line px-2 pt-2">
        <div className="grid grid-cols-4 gap-1 pb-2">
          {TABS.map((t) => (
            <button
              key={t.id}
              onClick={() => setTab(t.id)}
              aria-pressed={tab === t.id}
              className={`rounded-lg px-1.5 py-1.5 text-xs font-medium transition ${
                tab === t.id
                  ? 'bg-accent/10 text-accent'
                  : 'text-ink/60 hover:bg-surface/50 hover:text-ink/60'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
        {tab !== 'inspect' && (
          <div className="flex items-center justify-between px-1 py-1 text-[11px] text-ink/55">
            <span className="font-mono">
              Saved at turn {world.savedTurn?.toLocaleString() ?? '—'}
              {world.isRunning ? ' · live now' : ''}
            </span>
            <button
              onClick={() => setManualNonce((n) => n + 1)}
              className="rounded p-0.5 text-ink/55 transition hover:bg-surface/60 hover:text-ink/60"
              aria-label="Refresh"
              title="Refresh"
            >
              <svg viewBox="0 0 16 16" className="h-3.5 w-3.5 fill-current">
                <path d="M8 3V1L5 4l3 3V5a3 3 0 1 1-3 3H3a5 5 0 1 0 5-5Z" />
              </svg>
            </button>
          </div>
        )}
      </header>

      <div className="min-h-0 flex-1 overflow-auto">
        {tab === 'inspect' && (
          <InspectorContent
            focusedOrganism={world.focusedOrganism}
            activeActionNeuronId={world.activeActionNeuronId}
            onDefocus={world.defocusOrganism}
            snapshot={world.snapshot}
          />
        )}
        {tab === 'scorecard' && <ScorecardTab {...tabProps} />}
        {tab === 'ecology' && <EcologyTab {...tabProps} snapshot={world.snapshot} onSelect={world.focusOrganism} />}
        {tab === 'lineage' && <LineageTab {...tabProps} />}
        {tab === 'genome' && <GenomeTab {...tabProps} />}
        {tab === 'series' && <SeriesTab {...tabProps} />}
        {tab === 'find' && <FindTab key={world.worldName} {...tabProps} onFocusOrganism={world.focusOrganismById} />}
      </div>
    </aside>
  );
}
