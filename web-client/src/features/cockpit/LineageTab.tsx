import { formatFloat, formatInteger, SectionLabel } from '../../presentation';
import { colorForSpeciesId } from '../../speciesColor';
import type { StatsSummary } from '../../types';
import { worldClient } from '../sim/api/worldClient';
import { useRead } from '../sim/hooks/useRead';
import { Bar, TabFrame, type TabProps } from './primitives';

function Histogram({ counts }: { counts: number[] }) {
  const peak = Math.max(1, ...counts);
  return (
    <div className="flex h-12 items-end gap-0.5">
      {counts.map((c, i) => (
        <div key={i} className="flex h-full flex-1 items-end rounded-sm bg-muted/30">
          <div className="w-full rounded-sm bg-accent/50" style={{ height: `${(c / peak) * 100}%` }} />
        </div>
      ))}
    </div>
  );
}

function statLine(s: StatsSummary | null): string {
  if (!s) return 'n/a';
  return `min ${formatFloat(s.min, 1)} · p50 ${formatFloat(s.p50, 1)} · mean ${formatFloat(s.mean, 2)} · max ${formatFloat(s.max, 1)}`;
}

export function LineageTab({ worldName, revision }: TabProps) {
  const read = useRead(worldName, worldClient.getLineage, { revision });
  const lineage = read.data;
  return (
    <TabFrame state={read}>
      {lineage && (
        <>
          <div className="space-y-1.5">
            <SectionLabel>Generation distribution</SectionLabel>
            <Histogram counts={lineage.generation.histogram} />
            {lineage.generation_time != null && (
              <p className="text-xs text-ink/75">Mean parent age at birth · {formatFloat(lineage.generation_time, 1)} turns</p>
            )}
            <p className="font-mono text-[11px] text-ink/70">{statLine(lineage.generation.stats)}</p>
          </div>
          <div className="space-y-1.5">
            <div className="flex items-baseline justify-between">
              <SectionLabel>Founder lineages</SectionLabel>
              <span className="font-mono text-[11px] text-ink/65">{lineage.lineages.distinct} distinct</span>
            </div>
            {lineage.lineages.top.map((sp) => (
              <div key={sp.species_id} className="flex items-center gap-2 text-[11px]">
                <span
                  className="h-2 w-2 shrink-0 rounded-full"
                  style={{ backgroundColor: colorForSpeciesId(String(sp.species_id)) }}
                />
                <span className="w-14 shrink-0 truncate font-mono text-ink/70">#{sp.species_id}</span>
                <Bar frac={sp.pct / 100} />
                <span className="w-16 shrink-0 text-right font-mono text-ink/70">
                  {formatInteger(sp.count)} · {formatFloat(sp.pct, 1)}%
                </span>
              </div>
            ))}
          </div>
        </>
      )}
    </TabFrame>
  );
}
