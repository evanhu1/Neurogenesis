import { useState } from 'react';
import { formatFloat, formatInteger, formatPercent, SectionLabel } from '../../presentation';
import type { OrganismId, WorldSnapshot } from '../../types';
import { worldClient } from '../sim/api/worldClient';
import { useRead } from '../sim/hooks/useRead';
import { Bar, Sparkline, Stat, TabFrame, type TabProps } from './primitives';

const DEATH_CAUSES = [
  { key: 'starvation', label: 'Starvation', color: 'bg-[#b07a3a]' },
  { key: 'age', label: 'Age', color: 'bg-olive' },
  { key: 'predation', label: 'Predation', color: 'bg-clay' },
  { key: 'other', label: 'Other', color: 'bg-[#8a8374]' },
] as const;

function Habitat({ snapshot, onFocusOrganism }: {
  snapshot: WorldSnapshot;
  onFocusOrganism: (id: OrganismId) => void;
}) {
  const { organisms, foods, config, metrics } = snapshot;
  let plants = 0, descendants = 0, maxGeneration = 0;
  for (const f of foods) if (f.kind === 'Plant') plants++;
  for (const o of organisms) {
    if (o.generation > 0) descendants++;
    maxGeneration = Math.max(maxGeneration, o.generation);
  }
  const [cursor, setCursor] = useState(0);
  const featured = organisms.length ? organisms[cursor % organisms.length] : null;
  const counts = [
    ['Plants', plants, '#36a767'],
    ['Remains', foods.length - plants, '#d08339'],
    ['Descendants', descendants, '#21848d'],
    ['Founders', organisms.length - descendants, '#7b83b4'],
  ] as const;
  return (
    <div className="space-y-4 border-b border-line p-3.5">
      <div>
        <div className="flex items-center justify-between">
          <h2 className="text-lg font-semibold tracking-tight">Living world</h2>
          <span className="font-mono text-[11px] text-ink/70">{config.world_width} × {config.world_width} × {config.world_width}</span>
        </div>
        <p className="text-xs leading-5 text-ink/65">Turn {formatInteger(snapshot.turn)} · Highest generation {formatInteger(maxGeneration)}</p>
      </div>
      <dl className="grid grid-cols-2 gap-x-4 gap-y-3">
        {counts.map(([name, count, color]) =>
          <div key={name} className="border-l-2 pl-2.5" style={{ borderColor: color }}>
            <dt className="text-[11px] font-medium text-ink/65">{name}</dt>
            <dd className="font-mono text-lg font-medium tracking-tight">{formatInteger(count)}</dd>
          </div>,
        )}
      </dl>
      <div className="space-y-2">
        <SectionLabel>Last turn</SectionLabel>
        <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs">
          <Stat label="Births" value={formatInteger(metrics.reproductions_last_turn)} />
          <Stat label="Meals" value={formatInteger(metrics.consumptions_last_turn)} />
          <Stat label="Kills" value={formatInteger(metrics.predations_last_turn)} />
          <Stat label="Starvations" value={formatInteger(metrics.starvations_last_turn)} />
        </div>
      </div>
      {featured ? (
        <button className="flex w-full items-center justify-between rounded-xl border border-line bg-void px-3 py-2.5 text-left hover:bg-surface"
          onClick={() => { setCursor(cursor + 1); onFocusOrganism(featured.id); }}>
          <span>
            <span className="block text-[13px] font-semibold text-accent">Follow organism #{featured.id}</span>
            <span className="block text-[11px] text-ink/70">Gen {featured.generation} · {featured.reproductions_count} offspring · {featured.consumptions_count} meals</span>
          </span>
          <span className="text-lg text-accent" aria-hidden>↗</span>
        </button>
      ) : <p className="text-xs">The population is extinct. Create a new world to seed another population.</p>}
    </div>
  );
}

export function EcologyTab({ worldName, revision, snapshot, onFocusOrganism }: TabProps & {
  snapshot: WorldSnapshot | null;
  onFocusOrganism: (id: OrganismId) => void;
}) {
  const read = useRead(worldName, worldClient.getEco, { revision });
  const ecology = read.data;
  const trajectory = ecology?.trajectory;
  return (
    <>
      {snapshot && <Habitat snapshot={snapshot} onFocusOrganism={onFocusOrganism} />}
      <TabFrame state={read}>
        {ecology && (
          <>
            <SectionLabel>Saved history · turn {formatInteger(ecology.turn)}</SectionLabel>
            {!trajectory?.ticks ? (
              <p className="text-xs leading-5 text-ink/65">Pause after running to see population, food, and causes of death over time.</p>
            ) : (
              <>
                <div className="space-y-1">
                  <SectionLabel>Population</SectionLabel>
                  <div className="text-accent">
                    <Sparkline values={trajectory.population_series} className="text-accent/70" />
                  </div>
                </div>
                <div className="space-y-1">
                  <SectionLabel>Food</SectionLabel>
                  <Sparkline values={trajectory.food_series} className="text-olive" />
                </div>
                <div className="space-y-1.5">
                  <SectionLabel>Deaths by cause · {formatInteger(trajectory.deaths_by_cause.total)} total</SectionLabel>
                  {DEATH_CAUSES.map((cause) => {
                    const deaths = trajectory.deaths_by_cause;
                    const n = deaths[cause.key];
                    const frac = deaths.total > 0 ? n / deaths.total : 0;
                    return (
                      <div key={cause.key} className="flex items-center gap-2 text-[11px]">
                        <span className="w-16 shrink-0 text-ink/65">{cause.label}</span>
                        <Bar frac={frac} className={cause.color} />
                        <span className="w-16 shrink-0 text-right font-mono text-ink/70">
                          {formatInteger(n)} · {formatPercent(frac, 0)}
                        </span>
                      </div>
                    );
                  })}
                </div>
                <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-[11px]">
                  <Stat label="Births/tick" value={formatFloat(trajectory.births_per_tick, 4)} />
                  <Stat label="Deaths/tick" value={formatFloat(trajectory.deaths_per_tick, 4)} />
                  <Stat label="Meals/tick" value={formatFloat(trajectory.consumptions_per_tick, 4)} />
                  <Stat label="Kills/tick" value={formatFloat(trajectory.predations_per_tick, 4)} />
                  <Stat label="Carrying cap." value={formatFloat(trajectory.carrying_capacity_est, 1)} />
                </div>
              </>
            )}
          </>
        )}
      </TabFrame>
    </>
  );
}
