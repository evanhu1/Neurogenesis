import { useEffect, useState } from 'react';
import type { WorldController } from '../sim/hooks/useWorld';
import { InspectorContent } from '../inspector_panel/InspectorPanel';
import { EcologyTab } from './EcologyTab';
import { FindTab } from './FindTab';
import { GenomeTab } from './GenomeTab';
import { LineageTab } from './LineageTab';
import { ScorecardTab } from './ScorecardTab';
import { SeriesTab } from './SeriesTab';
import type { TabProps } from './primitives';

const TABS = {
  Ecology: (props, world) => (
    <EcologyTab {...props} snapshot={world.snapshot} onFocusOrganism={world.focusOrganism} />
  ),
  Inspect: (_, world) => (
    <InspectorContent
      focusedOrganism={world.focusedOrganism}
      activeActionNeuronId={world.activeActionNeuronId}
      onDefocus={world.defocusOrganism}
      snapshot={world.snapshot}
    />
  ),
  Lineage: props => <LineageTab {...props} />,
  Genome: props => <GenomeTab {...props} />,
  Scorecard: props => <ScorecardTab {...props} />,
  Series: props => <SeriesTab {...props} />,
  Find: ({ worldName }, world) => (
    <FindTab key={worldName} worldName={worldName} onFocusOrganism={world.focusOrganism} />
  ),
} satisfies Record<string, (props: TabProps, world: WorldController) => React.ReactElement>;

type Tab = keyof typeof TABS;
const labels = Object.keys(TABS) as Tab[];

export function CockpitPanel({ world }: { world: WorldController }) {
  const [tab, setTab] = useState<Tab>('Ecology');
  const [refresh, setRefresh] = useState(0);
  const revision = world.revision + refresh;

  useEffect(() => {
    if (world.focusedOrganismId != null) setTab('Inspect');
  }, [world.focusedOrganismId]);

  return (
    <aside className="flex h-full flex-col overflow-hidden rounded-2xl border border-line bg-panel/90 shadow-panel backdrop-blur">
      <header className="shrink-0 border-b border-line px-2 pt-2">
        <div className="grid grid-cols-4 gap-1 pb-2">
          {labels.map((label) => (
            <button
              key={label}
              onClick={() => setTab(label)}
              aria-pressed={tab === label}
              className={`rounded-lg px-1.5 py-1.5 text-xs font-medium transition ${
                tab === label
                  ? 'bg-accent/10 text-accent'
                  : 'text-ink/60 hover:bg-surface/50 hover:text-ink/60'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
        {tab !== 'Inspect' && (
          <div className="flex items-center justify-between px-1 py-1 text-[11px] text-ink/55">
            <span className="font-mono">
              Saved at turn {world.savedTurn?.toLocaleString() ?? '—'}
              {world.isRunning ? ' · live now' : ''}
            </span>
            <button
              onClick={() => setRefresh((n) => n + 1)}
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
        {TABS[tab]({ worldName: world.worldName, revision }, world)}
      </div>
    </aside>
  );
}
