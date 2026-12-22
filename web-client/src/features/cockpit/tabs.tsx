// The research-cockpit read tabs — each surfaces one cli read (scorecard, eco,
// lineage, genome, timeseries, find) as a designed panel. They fetch the live
// server endpoints and reflect the world file's last-persisted state (see
// `useWorldRead`). Styling matches the inspector: mono numerics, tracked labels.

import { useMemo, useState } from 'react';
import { colorForSpeciesId } from '../../speciesColor';
import type {
  OutcomeRates, WorldSnapshot, WorldOrganismState,
  StatsSummary,
} from '../../types';
import { worldClient } from '../sim/api/worldClient';
import { Bar, fmt, fmtInt, SectionLabel, Sparkline, useWorldRead } from './primitives';

export type TabProps = {
  worldName: string | null;
  revision: number;
  active: boolean;
};

function TabFrame({
  state,
  children,
}: {
  state: { loading: boolean; error: string | null; hasData: boolean };
  children: React.ReactNode;
}) {
  if (state.error) {
    return <p className="p-4 text-[11px] text-[#a4492e]">{state.error}</p>;
  }
  if (!state.hasData) {
    return (
      <p className="p-4 text-[11px] text-ink/60">{state.loading ? 'Loading…' : 'No data yet.'}</p>
    );
  }
  return <div className="space-y-4 p-3.5">{children}</div>;
}

// --- Scorecard -------------------------------------------------------------

export function ScorecardTab({ worldName, revision, active }: TabProps) {
  const read = useWorldRead(active, worldName, revision, () => worldClient.getScorecard(worldName!));
  const card = read.data;
  if (!card) {
    return <TabFrame state={{ loading: read.loading, error: read.error, hasData: false }}>{null}</TabFrame>;
  }
  const { counts, window_start_tick: start, window_end_tick: end, granular } = card;
  const intervals = granular.intervals;
  if (!intervals.length) {
    return <p className="p-4 text-xs text-ink/65">Advance the world to record its first outcomes.</p>;
  }
  const from = intervals.findIndex(m => m.tick > start) / intervals.length;
  const trend = (key: keyof OutcomeRates) => intervals.length > 1 && (
    <Sparkline values={intervals.map(row => row[key])} className="text-accent/70" highlightFrom={from} />
  );
  const meals = [
    ['Plants', 'plant_consumption_rate', counts.plant_meals],
    ['Direct prey', 'prey_consumption_rate', counts.prey_meals],
    ['Carrion', 'carrion_consumption_rate', counts.carrion_meals],
  ] as const;
  const ratios = [
    ['Attacked with prey in reach', 'attack_opportunity_rate', counts.attacks_in_reach,
      counts.prey_opportunities, 'No prey in reach'],
    ['Survived to age ' + card.survival_age, 'offspring_survival_rate', counts.survived,
      counts.survival_eligible, 'No births due for follow-up'],
  ] as const;
  return (
    <div className="space-y-4 p-3.5">
      <div className="space-y-2">
        <div className="flex items-center justify-between">
          <SectionLabel>Outcomes</SectionLabel>
          <span className="font-mono text-[11px] text-ink/70">
            {start + 1 === end ? 'Turn ' + fmtInt(end) : 'Turns ' + fmtInt(start + 1) + '–' + fmtInt(end)}
          </span>
        </div>
        {(card.partial || card.scaled) && (
          <p className="text-[11px] text-[#a4492e]">
            {card.partial && 'Partial history. '}{card.scaled && 'Scaled world.'}
          </p>
        )}
        <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs">
          <Stat label="Births" value={fmtInt(counts.births)} />
          <Stat label="Deaths" value={fmtInt(counts.deaths)} />
          <Stat label="Kills" value={fmtInt(counts.kills)} />
          <Stat label="Live descendants" value={fmtInt(card.living_descendants)} />
        </div>
      </div>
      <div className="space-y-2.5 border-t border-line pt-3">
        <SectionLabel>Meals per 1,000 organism turns</SectionLabel>
        <p className="text-[11px] text-ink/65">{fmtInt(counts.organism_turns)} organism turns observed</p>
        {meals.map(([label, key, count]) => (
          <div key={key}>
            <div className="flex items-baseline justify-between text-xs">
              <span>{label} <span className="text-[11px] text-ink/60">· {fmtInt(count)} meals</span></span>
              <span className="font-mono">{card[key] == null ? '—' : fmt(card[key] * 1000, 2)}</span>
            </div>
            {trend(key)}
          </div>
        ))}
      </div>
      <div className="space-y-3 border-t border-line pt-3">
        {ratios.map(([label, key, successes, total, empty]) => (
          <div key={key} className="space-y-0.5">
            <div className="flex items-baseline justify-between text-xs">
              <span>{label}</span>
              <span className="font-mono">{card[key] == null ? '—' : fmt(card[key] * 100, 1) + '%'}</span>
            </div>
            <p className="text-[11px] text-ink/60">
              {total ? fmtInt(successes) + ' of ' + fmtInt(total) : empty}
            </p>
            {trend(key)}
          </div>
        ))}
        <p className="text-[11px] leading-4 text-ink/65">
          Each birth counts once, {card.survival_age} turns later.
          {intervals.length > 1 && ' Shading marks the intervals pooled above. Each full interval spans ' + fmtInt(granular.report_every) + ' turns.'}
        </p>
      </div>
    </div>
  );
}

// --- Ecology ---------------------------------------------------------------

const DEATH_CAUSES = [
  { key: 'starvation', label: 'Starvation', color: 'bg-[#b07a3a]' },
  { key: 'age', label: 'Age', color: 'bg-[#7d8a5a]' },
  { key: 'predation', label: 'Predation', color: 'bg-[#a4492e]' },
  { key: 'other', label: 'Other', color: 'bg-[#8a8374]' },
] as const;

function Habitat({ snapshot, onSelect }: {
  snapshot: WorldSnapshot;
  onSelect: (o: WorldOrganismState) => void;
}) {
  const { organisms, foods, config, metrics } = snapshot;
  let plants = 0, descendants = 0, maxGeneration = 0;
  for (const f of foods) if (f.kind === 'Plant') plants++;
  for (const o of organisms) {
    if (o.generation > 0) descendants++;
    maxGeneration = Math.max(maxGeneration, o.generation);
  }
  const [cursor, setCursor] = useState(0);
  const featured = organisms[cursor % organisms.length];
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
        <p className="text-xs leading-5 text-ink/65">Turn {fmtInt(snapshot.turn)} · Highest generation {fmtInt(maxGeneration)}</p>
      </div>
      <dl className="grid grid-cols-2 gap-x-4 gap-y-3">
        {counts.map(([name, count, color]) =>
          <div key={name} className="border-l-2 pl-2.5" style={{ borderColor: color }}>
            <dt className="text-[11px] font-medium text-ink/65">{name}</dt>
            <dd className="font-mono text-lg font-medium tracking-tight">{fmtInt(count)}</dd>
          </div>,
        )}
      </dl>
      <div className="space-y-2">
        <SectionLabel>Last turn</SectionLabel>
        <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs">
          <Stat label="Births" value={fmtInt(metrics.reproductions_last_turn)} />
          <Stat label="Meals" value={fmtInt(metrics.consumptions_last_turn)} />
          <Stat label="Kills" value={fmtInt(metrics.predations_last_turn)} />
          <Stat label="Starvations" value={fmtInt(metrics.starvations_last_turn)} />
        </div>
      </div>
      {featured ? (
        <button className="flex w-full items-center justify-between rounded-xl border border-line bg-void px-3 py-2.5 text-left hover:bg-surface"
          onClick={() => { setCursor(cursor + 1); onSelect(featured); }}>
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

export function EcologyTab({ worldName, revision, active, snapshot, onSelect }: TabProps & {
  snapshot: WorldSnapshot | null;
  onSelect: (o: WorldOrganismState) => void;
}) {
  const read = useWorldRead(active, worldName, revision, () => worldClient.getEco(worldName!));
  const e = read.data;
  return (
    <>
    {snapshot && <Habitat snapshot={snapshot} onSelect={onSelect} />}
    <TabFrame state={{ loading: read.loading, error: read.error, hasData: !!e }}>
      {e && (
        <>
          <SectionLabel>Saved history · turn {fmtInt(e.turn)}</SectionLabel>
          {!e.trajectory || !e.trajectory.ticks ? (
            <p className="text-xs leading-5 text-ink/65">Pause after running to see population, food, and causes of death over time.</p>
          ) : (
            <>
              <div className="space-y-1">
                <SectionLabel>Population</SectionLabel>
                <div className="text-accent">
                  <Sparkline values={e.trajectory.population_series} className="text-accent/70" />
                </div>
              </div>
              <div className="space-y-1">
                <SectionLabel>Food</SectionLabel>
                <Sparkline values={e.trajectory.food_series} className="text-[#7d8a5a]" />
              </div>
              <div className="space-y-1.5">
                <SectionLabel>Deaths by cause · {fmtInt(e.trajectory.deaths_by_cause.total)} total</SectionLabel>
                {DEATH_CAUSES.map((cause) => {
                  const n = e.trajectory!.deaths_by_cause[cause.key];
                  const frac = e.trajectory!.deaths_by_cause.total > 0 ? n / e.trajectory!.deaths_by_cause.total : 0;
                  return (
                    <div key={cause.key} className="flex items-center gap-2 text-[11px]">
                      <span className="w-16 shrink-0 text-ink/65">{cause.label}</span>
                      <Bar frac={frac} className={cause.color} />
                      <span className="w-16 shrink-0 text-right font-mono text-ink/70">
                        {fmtInt(n)} · {(frac * 100).toFixed(0)}%
                      </span>
                    </div>
                  );
                })}
              </div>
              <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-[11px]">
                <Stat label="Births/tick" value={fmt(e.trajectory.births_per_tick, 4)} />
                <Stat label="Deaths/tick" value={fmt(e.trajectory.deaths_per_tick, 4)} />
                <Stat label="Meals/tick" value={fmt(e.trajectory.consumptions_per_tick, 4)} />
                <Stat label="Kills/tick" value={fmt(e.trajectory.predations_per_tick, 4)} />
                <Stat label="Carrying cap." value={fmt(e.trajectory.carrying_capacity_est, 1)} />
              </div>
            </>
          )}
        </>
      )}
    </TabFrame>
    </>
  );
}

// --- Lineage ---------------------------------------------------------------

function Histogram({ counts, className = 'bg-accent/50' }: { counts: number[]; className?: string }) {
  const peak = Math.max(1, ...counts);
  return (
    <div className="flex h-12 items-end gap-0.5">
      {counts.map((c, i) => (
        <div key={i} className="flex h-full flex-1 items-end rounded-sm bg-muted/30">
          <div className={`w-full rounded-sm ${className}`} style={{ height: `${(c / peak) * 100}%` }} />
        </div>
      ))}
    </div>
  );
}

function statLine(s: StatsSummary | null): string {
  if (!s) return 'n/a';
  return `min ${fmt(s.min, 1)} · p50 ${fmt(s.p50, 1)} · mean ${fmt(s.mean, 2)} · max ${fmt(s.max, 1)}`;
}

export function LineageTab({ worldName, revision, active }: TabProps) {
  const read = useWorldRead(active, worldName, revision, () => worldClient.getLineage(worldName!));
  const l = read.data;
  return (
    <TabFrame state={{ loading: read.loading, error: read.error, hasData: !!l }}>
      {l && (
        <>
          <div className="space-y-1.5">
            <SectionLabel>Generation distribution</SectionLabel>
            <Histogram counts={l.generation.histogram} />
            {l.generation_time != null && (
              <p className="text-xs text-ink/75">Mean parent age at birth · {fmt(l.generation_time, 1)} turns</p>
            )}
            <p className="font-mono text-[11px] text-ink/70">{statLine(l.generation.stats)}</p>
          </div>
          <div className="space-y-1.5">
            <div className="flex items-baseline justify-between">
              <SectionLabel>Founder lineages</SectionLabel>
              <span className="font-mono text-[11px] text-ink/65">{l.lineages.distinct} distinct</span>
            </div>
            {l.lineages.top.map((sp) => (
              <div key={sp.species_id} className="flex items-center gap-2 text-[11px]">
                <span
                  className="h-2 w-2 shrink-0 rounded-full"
                  style={{ backgroundColor: colorForSpeciesId(String(sp.species_id)) }}
                />
                <span className="w-14 shrink-0 truncate font-mono text-ink/70">#{sp.species_id}</span>
                <Bar frac={sp.pct / 100} />
                <span className="w-16 shrink-0 text-right font-mono text-ink/70">
                  {fmtInt(sp.count)} · {sp.pct.toFixed(1)}%
                </span>
              </div>
            ))}
          </div>
        </>
      )}
    </TabFrame>
  );
}

// --- Genome ----------------------------------------------------------------

export function GenomeTab({ worldName, revision, active }: TabProps) {
  const read = useWorldRead(active, worldName, revision, () => worldClient.getGenome(worldName!));
  const g = read.data;
  const grouped = useMemo(() => {
    const byGroup = new Map<string, { name: string; stats: StatsSummary | null }[]>();
    for (const [name, gene] of Object.entries(g?.genes ?? {})) {
      const list = byGroup.get(gene.group) ?? [];
      list.push({ name, stats: gene.stats });
      byGroup.set(gene.group, list);
    }
    return [...byGroup.entries()];
  }, [g]);
  const mutations = Object.entries(g?.mutation_rates ?? {});
  const hot = mutations.filter(([, m]) => m.state === 'hot').sort((a, b) => b[1].mean - a[1].mean);
  const cold = mutations.filter(([, m]) => m.state === 'cold');

  return (
    <TabFrame state={{ loading: read.loading, error: read.error, hasData: !!g }}>
      {g && (
        <>
          {g.genes.recurrent_inputs?.stats && (
            <Stat label="Recurrence enabled" value={fmt(100 * g.genes.recurrent_inputs.stats.mean, 1) + '%'} />
          )}
          {g.baseline_turn != null && g.drift && Object.keys(g.drift).length > 0 && (
            <div className="space-y-1.5">
              <SectionLabel>Change since turn {fmtInt(g.baseline_turn)}</SectionLabel>
              {['vision_distance', 'num_neurons', 'num_synapses', 'body_mass', 'recurrent_inputs'].map((key) => {
                const delta = g.drift?.[key];
                if (delta == null) return null;
                return (
                  <div key={key} className="flex justify-between gap-2 text-[11px] text-ink/75">
                    <span>{key.replaceAll('_', ' ')}</span>
                    <span className="font-mono">{delta > 0 ? '+' : ''}{fmt(delta, 3)}</span>
                  </div>
                );
              })}
            </div>
          )}
          {grouped.map(([group, genes]) => (
            <div key={group} className="space-y-1">
              <SectionLabel>{group}</SectionLabel>
              <dl className="grid grid-cols-[auto_1fr] items-baseline gap-x-3 gap-y-0.5 text-[11px]">
                {genes.map((gene) => (
                  <div key={gene.name} className="contents">
                    <dt className="truncate text-ink/65">{gene.name}</dt>
                    <dd className="truncate text-right font-mono text-ink/75">
                      {gene.stats ? `${fmt(gene.stats.mean, 3)} · [${fmt(gene.stats.min, 2)}, ${fmt(gene.stats.max, 2)}]` : 'n/a'}
                    </dd>
                  </div>
                ))}
              </dl>
            </div>
          ))}
          <div className="space-y-1.5">
            <SectionLabel>Mutation rates</SectionLabel>
            {hot.length > 0 ? (
              <div className="space-y-1">
                {hot.map(([name, m]) => (
                  <div key={name} className="flex items-center gap-2 text-[11px]">
                    <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-accent" />
                    <span className="flex-1 truncate text-ink/55">{name}</span>
                    <span className="font-mono text-ink/60">{fmt(m.mean, 5)}</span>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-[11px] text-ink/55">No hot mutation rates.</p>
            )}
            {cold.length > 0 && (
              <p className="text-[11px] leading-4 text-ink/55">
                <span className="uppercase tracking-wide">cold ({cold.length}):</span>{' '}
                {cold.map(([name]) => name).join(', ')}
              </p>
            )}
          </div>
        </>
      )}
    </TabFrame>
  );
}

// --- Timeseries ------------------------------------------------------------

const SERIES_COLUMNS = [
  'population',
  'descendants',
  'food',
  'births',
  'deaths',
  'consumptions',
  'predations',
  'reproductions',
  'plant_consumption_rate',
  'prey_consumption_rate',
  'carrion_consumption_rate',
  'attack_opportunity_rate',
  'offspring_survival_rate',
  'pop',
] as const;

const DEFAULT_SERIES = ['population', 'food', 'plant_consumption_rate', 'prey_consumption_rate', 'carrion_consumption_rate'];

export function SeriesTab({ worldName, revision, active }: TabProps) {
  const [cols, setCols] = useState<string[]>(DEFAULT_SERIES);
  const read = useWorldRead(active, worldName, revision + "/" + cols.join(), () =>
    worldClient.getTimeseries(worldName!, cols),
  );
  const data = read.data;

  const toggle = (col: string) => {
    setCols(prev => {
      if (!prev.includes(col)) return [...prev, col];
      return prev.length === 1 ? prev : prev.filter(c => c !== col);
    });
  };

  return (
    <TabFrame state={{ loading: read.loading, error: read.error, hasData: !!data }}>
      <div className="flex flex-wrap gap-1">
        {SERIES_COLUMNS.map((col) => {
          const on = cols.includes(col);
          return (
            <button
              key={col}
              onClick={() => toggle(col)}
              className={`rounded-full border px-2 py-0.5 font-mono text-[11px] transition ${
                on
                  ? 'border-accent/40 bg-accent/15 text-ink/70'
                  : 'border-line bg-surface/40 text-ink/60 hover:text-ink/55'
              }`}
            >
              {col}
            </button>
          );
        })}
      </div>
      <div className="space-y-3">
        {data &&
          cols.map((col) => {
            const series = data[col];
            if (!series) return null;
            const last = series.at(-1);
            return (
              <div key={col} className="space-y-1">
                <div className="flex items-baseline justify-between">
                  <span className="font-mono text-[11px] text-ink/70">{col}</span>
                  <span className="font-mono text-[11px] text-ink/70">{fmt(last ?? null, 4)}</span>
                </div>
                <Sparkline values={series} className="text-ink/70" />
              </div>
            );
          })}
      </div>
    </TabFrame>
  );
}

// --- Find ------------------------------------------------------------------

export function FindTab({
  worldName,
  onFocusOrganism,
}: TabProps & { onFocusOrganism: (id: number) => void }) {
  const [expr, setExpr] = useState('reproduction_ready == 1');
  const [limit, setLimit] = useState(20);
  const [result, setResult] = useState<{ matched: number; shown: number; rows: Record<string, number | boolean>[] } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const run = () => {
    if (!worldName || !expr.trim()) return;
    setLoading(true);
    setError(null);
    void worldClient
      .find(worldName, expr.trim(), limit, ['id', 'x', 'y', 'z', 'energy', 'age', 'generation'])
      .then((r) => setResult(r))
      .catch((e: unknown) => setError(e instanceof Error ? e.message : 'find failed'))
      .finally(() => setLoading(false));
  };

  const columns = result && result.rows.length > 0 ? Object.keys(result.rows[0]) : [];

  return (
    <div className="space-y-3 p-3.5">
      <div className="space-y-1.5">
        <SectionLabel>Predicate</SectionLabel>
        <textarea
          value={expr}
          onChange={(ev) => setExpr(ev.target.value)}
          onKeyDown={(ev) => {
            if (ev.key === 'Enter' && (ev.metaKey || ev.ctrlKey)) run();
          }}
          rows={2}
          placeholder="energy > 100 and age < 50"
          className="w-full resize-none rounded-lg border border-line bg-surface/40 px-2.5 py-1.5 font-mono text-[11px] text-ink/80 outline-none focus:border-accent/40"
        />
        <div className="flex items-center gap-2">
          <label className="flex items-center gap-1.5 text-[11px] text-ink/65">
            limit
            <input
              type="number"
              min={1}
              value={limit}
              onChange={(ev) => setLimit(Math.max(1, Number(ev.target.value) || 1))}
              className="w-16 rounded-md border border-line bg-surface/40 px-1.5 py-0.5 font-mono text-[11px] text-ink/70 outline-none"
            />
          </label>
          <button
            onClick={run}
            disabled={loading}
            className="rounded-md bg-accent px-3 py-1 text-[11px] font-semibold text-white transition hover:bg-accent/90 disabled:opacity-50"
          >
            {loading ? 'Running…' : 'Run'}
          </button>
        </div>
        <p className="text-[11px] leading-4 text-ink/55">
          Use id, x, y, z, energy, health, age, generation, species, consumptions, plant, prey, reproductions,
          neurons, synapses, vision, hue, hebb_eta, body_mass, reproduction_ready or recurrent_inputs (0 or 1). Join comparisons with and/or.
        </p>
      </div>

      {error && <p className="text-[11px] text-[#a4492e]">{error}</p>}

      {result && (
        <div className="space-y-1.5">
          <SectionLabel>
            {result.matched} match{result.matched === 1 ? '' : 'es'}
            {result.matched > result.shown ? ` · showing ${result.shown}` : ''}
          </SectionLabel>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-[11px]">
              <thead>
                <tr className="text-ink/60">
                  {columns.map((c) => (
                    <th key={c} className="px-1 py-0.5 font-medium">
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="font-mono text-ink/70">
                {result.rows.map((row, i) => (
                  <tr
                    key={i}
                    onClick={() => typeof row.id === 'number' && onFocusOrganism(row.id)}
                    className="cursor-pointer border-t border-line/60 transition hover:bg-surface/50"
                  >
                    {columns.map((c) => (
                      <td key={c} className="px-1 py-0.5">
                        {typeof row[c] === 'boolean' ? (row[c] ? 'yes' : 'no') : Number.isInteger(row[c]) ? row[c] : row[c].toFixed(2)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

// Small shared stat cell used by ecology.
function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-baseline justify-between gap-2">
      <span className="text-ink/65">{label}</span>
      <span className="font-mono text-ink/75">{value}</span>
    </div>
  );
}
