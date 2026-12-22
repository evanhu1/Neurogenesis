import { useMemo } from 'react';
import { formatFloat, formatInteger, formatPercent, SectionLabel } from '../../presentation';
import type { StatsSummary } from '../../types';
import { worldClient } from '../sim/api/worldClient';
import { useRead } from '../sim/hooks/useRead';
import { Stat, TabFrame, type TabProps } from './primitives';

export function GenomeTab({ worldName, revision }: TabProps) {
  const read = useRead(worldName, worldClient.getGenome, { revision });
  const genome = read.data;
  const grouped = useMemo(() => {
    const byGroup = new Map<string, { name: string; stats: StatsSummary | null }[]>();
    for (const [name, gene] of Object.entries(genome?.genes ?? {})) {
      const list = byGroup.get(gene.group) ?? [];
      list.push({ name, stats: gene.stats });
      byGroup.set(gene.group, list);
    }
    return [...byGroup.entries()];
  }, [genome]);
  const mutations = Object.entries(genome?.mutation_rates ?? {});
  const hot = mutations.filter(([, m]) => m.state === 'hot').sort((a, b) => b[1].mean - a[1].mean);
  const cold = mutations.filter(([, m]) => m.state === 'cold');

  return (
    <TabFrame state={read}>
      {genome && (
        <>
          {genome.genes.recurrent_inputs?.stats && (
            <Stat label="Recurrence enabled" value={formatPercent(genome.genes.recurrent_inputs.stats.mean)} />
          )}
          {genome.baseline_turn != null && genome.drift && Object.keys(genome.drift).length > 0 && (
            <div className="space-y-1.5">
              <SectionLabel>Change since turn {formatInteger(genome.baseline_turn)}</SectionLabel>
              {['vision_distance', 'num_neurons', 'num_synapses', 'body_mass', 'recurrent_inputs'].map((key) => {
                const delta = genome.drift?.[key];
                if (delta == null) return null;
                return (
                  <div key={key} className="flex justify-between gap-2 text-[11px] text-ink/75">
                    <span>{key.replaceAll('_', ' ')}</span>
                    <span className="font-mono">{delta > 0 ? '+' : ''}{formatFloat(delta, 3)}</span>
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
                      {gene.stats ? `${formatFloat(gene.stats.mean, 3)} · [${formatFloat(gene.stats.min, 2)}, ${formatFloat(gene.stats.max, 2)}]` : 'n/a'}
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
                    <span className="font-mono text-ink/60">{formatFloat(m.mean, 5)}</span>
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
