import { useCallback, useMemo, useState } from 'react';
import { colorForSpeciesId } from '../../presentation';
import type { SpeciesId } from '../../types';
import type { SpeciesPopulationPoint } from '../sim/history';
import { lineageChart, MAX_VISIBLE_SPECIES } from './lineageChart';

type SpeciesPopulationChartProps = {
  history: SpeciesPopulationPoint[];
  focusedSpeciesId: SpeciesId | null;
  onSpeciesClick: (speciesId: SpeciesId) => void;
};

export function SpeciesPopulationChart({
  history,
  focusedSpeciesId,
  onSpeciesClick,
}: SpeciesPopulationChartProps) {
  const [pinnedSpeciesIds, setPinnedSpeciesIds] = useState<SpeciesId[]>([]);
  const chartData = useMemo(
    () => lineageChart(history, pinnedSpeciesIds, focusedSpeciesId),
    [focusedSpeciesId, history, pinnedSpeciesIds],
  );

  const onSpeciesSeriesClick = useCallback(
    (speciesId: SpeciesId) => {
      setPinnedSpeciesIds((previous) =>
        [speciesId, ...previous.filter((id) => id !== speciesId)].slice(0, MAX_VISIBLE_SPECIES),
      );
      onSpeciesClick(speciesId);
    },
    [onSpeciesClick],
  );

  if (!chartData) {
    return (
      <div className="mt-1 font-mono text-[11px] text-ink/50">
        No living lineages
      </div>
    );
  }

  const { samples, series, maxCount, turnStart, turnEnd } = chartData;

  const chartWidth = 300;
  const chartHeight = 165;
  const padLeft = 36;
  const padRight = 12;
  const padTop = 10;
  const padBottom = 24;
  const innerWidth = chartWidth - padLeft - padRight;
  const innerHeight = chartHeight - padTop - padBottom;
  const turnSpan = Math.max(1, turnEnd - turnStart);

  return (
    <div className="mt-1">
      {samples.length < 2 ? (
        <p className="mt-2 rounded-lg bg-void px-3 py-2 text-xs leading-5 text-ink/65">
          Run the world to track population changes. Choose a lineage to follow a member.
        </p>
      ) : <svg
        viewBox={`0 0 ${chartWidth} ${chartHeight}`}
        className="h-40 w-full rounded-lg border border-line bg-void/70"
      >
        <title>Largest living lineages over turns</title>
        <line
          x1={padLeft}
          y1={padTop}
          x2={padLeft}
          y2={chartHeight - padBottom}
          stroke="#becfce"
          strokeWidth={1}
        />
        <line
          x1={padLeft}
          y1={chartHeight - padBottom}
          x2={chartWidth - padRight}
          y2={chartHeight - padBottom}
          stroke="#becfce"
          strokeWidth={1}
        />
        {series.map((item) => {
          const points = item.counts
            .map((count, index) => {
              const x = padLeft + ((samples[index].turn - turnStart) / turnSpan) * innerWidth;
              const y = padTop + ((maxCount - count) / maxCount) * innerHeight;
              return `${x.toFixed(2)},${y.toFixed(2)}`;
            })
            .join(' ');

          return (
            <polyline
              key={item.id}
              points={points}
              fill="none"
              stroke={colorForSpeciesId(item.id)}
              strokeWidth={item.id === focusedSpeciesId ? 3 : 2.25}
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          );
        })}
        <text x={4} y={padTop + 8} className="fill-ink/65 text-[11px] font-mono">
          {maxCount}
        </text>
        <text
          x={padLeft}
          y={chartHeight - 6}
          className="fill-ink/65 text-[11px] font-mono"
          textAnchor="start"
        >
          {turnStart}
        </text>
        <text
          x={chartWidth - padRight}
          y={chartHeight - 6}
          className="fill-ink/65 text-[11px] font-mono"
          textAnchor="end"
        >
          {turnEnd}
        </text>
      </svg>}
      <div className="mt-1.5 flex gap-1.5 overflow-x-auto scrollbar-none font-mono text-[11px] text-ink/70">
        {[...series]
          .sort((a, b) => b.latestCount - a.latestCount)
          .map((item) => (
            <button
              key={item.id}
              title={`Inspect lineage ${item.id}`}
              onClick={() => onSpeciesSeriesClick(item.id)}
              className={`flex shrink-0 items-center gap-1.5 rounded-full border px-2 py-0.5 transition ${
                item.id === focusedSpeciesId
                  ? 'border-accent/50 bg-accent/10 text-ink'
                  : 'border-line bg-surface/50 hover:bg-surface'
              }`}
            >
              <span
                className="inline-block h-2.5 w-2.5 rounded-full"
                style={{ backgroundColor: colorForSpeciesId(item.id) }}
              />
              <span>{`${item.id}: ${item.latestCount}`}</span>
            </button>
          ))}
      </div>
    </div>
  );
}
