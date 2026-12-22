import { useCallback, useState } from 'react';
import { formatFloat } from '../../presentation';
import { worldClient } from '../sim/api/worldClient';
import { useRead } from '../sim/hooks/useRead';
import { Sparkline, TabFrame, type TabProps } from './primitives';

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

export function SeriesTab({ worldName, revision }: TabProps) {
  const [cols, setCols] = useState<string[]>(DEFAULT_SERIES);
  const load = useCallback((name: string) => worldClient.getTimeseries(name, cols), [cols]);
  const read = useRead(worldName, load, { revision });
  const data = read.data;

  const toggle = (col: string) => {
    setCols(prev => {
      if (!prev.includes(col)) return [...prev, col];
      return prev.length === 1 ? prev : prev.filter(c => c !== col);
    });
  };

  return (
    <TabFrame state={read}>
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
                  <span className="font-mono text-[11px] text-ink/70">{formatFloat(last ?? null, 4)}</span>
                </div>
                <Sparkline values={series} className="text-ink/70" />
              </div>
            );
          })}
      </div>
    </TabFrame>
  );
}
