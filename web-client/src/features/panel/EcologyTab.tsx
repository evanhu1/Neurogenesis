import type { EcoTrajectory, ScorecardInterval, WorldSnapshot } from '../../types';
import { Section } from '../../ui/controls';
import { int, percent } from '../../ui/format';
import { CONTRAST_SERIES, SERIES } from '../../ui/colors';
import { TimeChart } from '../../ui/TimeChart';
import { worldClient } from '../sim/api/worldClient';
import { useRead } from '../sim/hooks/useRead';
import { ReadStatus, type ReadProps } from './read';

function Now({ snapshot }: { snapshot: WorldSnapshot }) {
  let plants = 0, generation = 0;
  for (const food of snapshot.foods) if (food.kind === 'Plant') plants++;
  for (const organism of snapshot.organisms) generation = Math.max(generation, organism.generation);
  const counts = [
    ['Organisms', snapshot.organisms.length],
    ['Plants', plants],
    ['Remains', snapshot.foods.length - plants],
    ['Top generation', generation],
  ] as const;
  return (
    <dl className="flex justify-between">
      {counts.map(([label, value]) => (
        <div key={label} className="flex flex-col-reverse">
          <dt className="text-xs text-mist">{label}</dt>
          <dd className="text-lg font-semibold tabular-nums">{int(value)}</dd>
        </div>
      ))}
    </dl>
  );
}

async function readEcology(name: string) {
  const [eco, card] = await Promise.all([worldClient.getEco(name), worldClient.getScorecard(name)]);
  return { eco, intervals: card.granular.intervals };
}

export function EcologyTab({ worldName, revision, active, snapshot }: ReadProps & { snapshot: WorldSnapshot | null }) {
  const read = useRead(active ? worldName : null, readEcology, { revision, retain: true });
  const history = read.data?.eco.trajectory;
  return (
    <div className="space-y-7">
      {snapshot && <Now snapshot={snapshot} />}
      {snapshot?.organisms.length === 0 && (
        <p>The population is extinct. Create a new world from the menu at the top left.</p>
      )}
      {!read.data || read.error ? <ReadStatus error={read.error} /> : !history?.ticks ? (
        <p className="text-mist">Run or advance the world to record its history.</p>
      ) : (
        <History history={history} turn={read.data.eco.turn} intervals={read.data.intervals} />
      )}
    </div>
  );
}

function History({ history, turn, intervals }: {
  history: EcoTrajectory;
  turn: number;
  intervals: ScorecardInterval[];
}) {
  const start = turn - history.ticks;
  const samples = history.population_series.length;
  const turns = history.population_series.map((_, i) => Math.round(start + ((i + 1) / samples) * history.ticks));
  const rate = (key: 'births' | 'deaths') => intervals.map((row, i) =>
    row.counts[key] / Math.max(1, row.tick - (intervals[i - 1]?.tick ?? start)));
  const deaths = history.deaths_by_cause;
  const causes = [
    ['Killed', deaths.predation],
    ['Starved', deaths.starvation],
    ['Burned by the sun', deaths.sunburn],
    ['Old age', deaths.age],
    ['Other', deaths.other],
  ].filter(([, n]) => n) as [string, number][];
  causes.sort((a, b) => b[1] - a[1]);
  return (
    <>
      <TimeChart title="Population" turns={turns} format={int}
        series={[{ name: 'Population', color: SERIES, values: history.population_series }]} />
      <TimeChart title="Food" note="plants and remains" turns={turns} format={int}
        series={[{ name: 'Food', color: SERIES, values: history.food_series }]} />
      {intervals.length > 0 && (
        <TimeChart title="Per turn" turns={intervals.map(row => row.tick)} format={v => v == null ? '–' : v.toFixed(1)} series={[
          { name: 'Births', color: SERIES, values: rate('births') },
          { name: 'Deaths', color: CONTRAST_SERIES, values: rate('deaths') },
        ]} />
      )}
      {deaths.total > 0 && (
        <Section title="Causes of death" aside={`${int(deaths.total)} deaths`}>
          <dl className="space-y-2.5">
            {causes.map(([label, n]) => (
              <div key={label} className="grid grid-cols-[1fr_auto_3rem] items-baseline gap-x-2 tabular-nums">
                <dt>{label}</dt>
                <dd className="text-mist">{int(n)}</dd>
                <dd className="text-right font-semibold">{percent(n / deaths.total)}</dd>
                <div className="col-span-3 mt-1 h-1.5 rounded-r bg-mist" style={{ width: `${(100 * n) / deaths.total}%`, minWidth: 2 }} />
              </div>
            ))}
          </dl>
        </Section>
      )}
    </>
  );
}
