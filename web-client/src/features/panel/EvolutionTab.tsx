import { useState, type ReactNode } from 'react';
import type { GenomeView } from '../../types';
import { Facts, Section } from '../../ui/controls';
import { int, num, percent, words } from '../../ui/format';
import { worldClient } from '../sim/api/worldClient';
import { useRead } from '../sim/hooks/useRead';
import { ReadStatus, type ReadProps } from './read';

const traitLabels: Record<string, string> = {
  num_neurons: 'Hidden neurons',
  num_synapses: 'Connections',
  vision_distance: 'Vision range',
  body_mass: 'Body mass',
  max_organism_age: 'Maximum age',
  age_of_maturity: 'Age of maturity',
  hebb_eta_gain: 'Learning rate',
  juvenile_eta_scale: 'Learning boost when young',
  max_weight_delta_per_tick: 'Largest weight change',
  synapse_prune_threshold: 'Pruning threshold',
  eligibility_retention: 'Memory trace',
};

async function readEvolution(name: string) {
  const [lineage, genome] = await Promise.all([worldClient.getLineage(name), worldClient.getGenome(name)]);
  return { lineage, genome };
}

export function EvolutionTab({ worldName, revision, active, lineages, note }: ReadProps & {
  lineages: ReactNode;
  note: ReactNode;
}) {
  const read = useRead(active ? worldName : null, readEvolution, { revision, retain: true });
  return (
    <div className="space-y-8">
      {lineages}
      {note}
      {!read.data || read.error ? <ReadStatus error={read.error} />
        : read.data.genome.population === 0 ? <p className="text-mist">No living organisms.</p>
        : <>
          <Section title="Generations" aside={read.data.lineage.generation_time != null &&
            `Parents are ${int(read.data.lineage.generation_time)} turns old on average`}>
            <Generations counts={read.data.lineage.generation.histogram} />
          </Section>
          <Traits genome={read.data.genome} />
        </>}
    </div>
  );
}

function Generations({ counts }: { counts: number[] }) {
  const [hover, setHover] = useState<number | null>(null);
  const peak = Math.max(1, ...counts);
  const mode = counts.indexOf(peak);
  const at = hover ?? Math.max(0, mode);
  return (
    <figure onPointerLeave={() => setHover(null)}>
      <figcaption className="mb-1.5 text-mist">
        <span className="font-semibold text-foam">{int(counts[at])}</span> organisms in generation {at}{hover == null && ', the most common'}
      </figcaption>
      <div className="flex h-20 items-end border-b border-rim" role="img" aria-label={`Organisms by generation, from 0 to ${counts.length - 1}. Most are in generation ${mode}.`}>
        {counts.map((n, i) => (
          <div key={i} className="flex h-full min-w-0 flex-1 items-end px-px" onPointerEnter={() => setHover(i)}>
            <div className={`w-full rounded-t-sm ${i === at ? 'bg-lamp' : 'bg-sea'}`} style={{ height: `${(n / peak) * 100}%` }} />
          </div>
        ))}
      </div>
      <div className="mt-1 flex justify-between text-xs tabular-nums text-mist"><span>0</span><span>{counts.length - 1}</span></div>
    </figure>
  );
}

function formatDrift(drift: number | undefined, mean: number) {
  if (drift == null) return '–';
  if (drift !== 0 && Math.abs(drift) < Math.abs(mean) * 0.001) return '≈0';
  return (drift > 0 ? '+' : '') + num(drift);
}

function Traits({ genome }: { genome: GenomeView }) {
  const drifted = genome.baseline_turn != null;
  const traits = Object.entries(genome.genes).filter(([name, gene]) => name !== 'recurrent_inputs' && gene.stats);
  const recurrence = genome.genes.recurrent_inputs?.stats?.mean;
  const rates = Object.entries(genome.mutation_rates).sort((a, b) => b[1].mean - a[1].mean);
  return (
    <Section title="Inherited traits" aside={drifted && `Change since turn ${int(genome.baseline_turn)}`}>
      <table className="w-full tabular-nums">
        <thead className="text-xs text-mist">
          <tr>
            <th className="pb-1 text-left font-normal">Trait</th>
            <th className="pb-1 text-right font-normal">Mean</th>
            {drifted && <th className="pb-1 text-right font-normal">Change</th>}
            <th className="pb-1 text-right font-normal">Range</th>
          </tr>
        </thead>
        <tbody>
          {traits.map(([name, { stats }]) => {
            const drift = genome.drift?.[name];
            return (

            <tr key={name} className="border-t border-rim/50">
              <th className="py-1.5 text-left font-normal">{traitLabels[name] ?? name}</th>
              <td className="text-right font-semibold">{num(stats!.mean)}</td>
              {drifted && <td className="text-right">{formatDrift(drift, stats!.mean)}</td>}
              <td className="text-right text-mist">{num(stats!.min)} to {num(stats!.max)}</td>
            </tr>
            );
          })}
        </tbody>
      </table>
      {recurrence != null && (
        <p className="mt-3 text-mist"><span className="font-semibold text-foam">{percent(recurrence)}</span> carry the gene for recurrent connections.</p>
      )}
      <details className="mt-3">
        <summary className="cursor-pointer list-none text-mist underline underline-offset-2 hover:text-foam">Mean mutation rates</summary>
        <div className="mt-2.5"><Facts rows={rates.map(([name, { mean }]) => [words(name), mean ? num(mean) : 'Off'])} /></div>
      </details>
    </Section>
  );
}
