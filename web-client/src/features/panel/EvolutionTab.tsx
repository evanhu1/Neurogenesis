import { useState } from 'react';
import type { GenomeView, GuildInstincts } from '../../types';
import { Section } from '../../ui/controls';
import { int, num, percent, traitLabel } from '../../ui/format';
import { worldClient } from '../sim/api/worldClient';
import { useRead } from '../sim/hooks/useRead';
import { ReadStatus, type ReadProps } from './read';

async function readEvolution(name: string) {
  const [instincts, generations, genome] = await Promise.all([
    worldClient.getInstincts(name), worldClient.getGenerations(name), worldClient.getGenome(name),
  ]);
  return { instincts, generations, genome };
}

export function EvolutionTab({ worldName, revision, active }: ReadProps) {
  const read = useRead(active ? worldName : null, readEvolution, { revision, retain: true });
  return (
    <div className="space-y-8">
      {!read.data || read.error ? <ReadStatus error={read.error} />
        : read.data.genome.population === 0 ? <p className="text-mist">No living organisms.</p>
        : <>
          {read.data.instincts.guilds.map((guild) => <Instincts key={guild.guild} guild={guild} />)}
          <Section title="Generations" aside={read.data.generations.generation_time != null &&
            `Parents are ${int(read.data.generations.generation_time)} turns old on average`}>
            <Generations counts={read.data.generations.generation.histogram} />
          </Section>
          <Traits genome={read.data.genome} />
        </>}
    </div>
  );
}

function Instincts({ guild: { guild, living, instincts } }: { guild: GuildInstincts }) {
  if (!living) return null;
  return (
    <Section title={`What ${guild.toLowerCase()} have evolved to do`} aside={`${int(living)} living`}>
      {!instincts.length ? <p className="text-mist">No reaction is common yet.</p> : (
        <ul className="space-y-1.5">
          {instincts.slice(0, 10).map(({ says, share }) => (
            <li key={says} className="flex items-baseline justify-between gap-4">
              <span className="first-letter:uppercase">{says}</span>
              <span className="tabular-nums text-mist">{percent(share)}</span>
            </li>
          ))}
        </ul>
      )}
    </Section>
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
          <div key={i} className={`flex h-full min-w-0 flex-1 items-end ${counts.length <= 50 ? 'px-px' : ''}`} onPointerEnter={() => setHover(i)}>
            <div className={`w-full rounded-t-sm ${i === at ? 'bg-lamp' : 'bg-mist'}`} style={{ height: `${(n / peak) * 100}%` }} />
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
              <th className="py-1.5 text-left font-normal">{traitLabel(name)}</th>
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
    </Section>
  );
}
