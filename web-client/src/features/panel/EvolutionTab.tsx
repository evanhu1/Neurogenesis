import { useState } from 'react';
import type { GenomeView, OrganismId, Species, SpeciesView } from '../../types';
import { Button, Section, Swatch } from '../../ui/controls';
import { int, num, percent, TRAITS } from '../../ui/format';
import { livingOf } from '../../ui/intent';
import { worldClient } from '../sim/api/worldClient';
import { useRead } from '../sim/hooks/useRead';
import { ReadStatus, type ReadProps } from './read';

async function readEvolution(name: string) {
  const [species, generations, genome] = await Promise.all([
    worldClient.getSpecies(name), worldClient.getGenerations(name), worldClient.getGenome(name),
  ]);
  return { species, generations, genome };
}

type Select = { onSelect: (id: OrganismId) => void };

function useFew<T>(items: T[], few: number) {
  const [all, setAll] = useState(false);
  const shown = all ? items : items.slice(0, few);
  const more = shown.length < items.length && (
    <button type="button" className="mt-1 text-mist hover:text-foam" onClick={() => setAll(true)}>
      Show {items.length - shown.length} more
    </button>
  );
  return { shown, more };
}

export function EvolutionTab({ worldName, revision, active, onSelect }: ReadProps & Select) {
  const read = useRead(active ? worldName : null, readEvolution, { revision, retain: true });
  return (
    <div className="space-y-8">
      {!read.data || read.error ? <ReadStatus error={read.error} />
        : read.data.genome.population === 0 ? <p className="text-mist">No living organisms.</p>
        : <>
          <Species view={read.data.species} onSelect={onSelect} />
          <Section title="Generations" aside={read.data.generations.generation_time != null &&
            `Parents are ${int(read.data.generations.generation_time)} turns old on average`}>
            <Generations counts={read.data.generations.generation.histogram} />
          </Section>
          <Traits genome={read.data.genome} />
        </>}
    </div>
  );
}

function Species({ view: { species, living }, onSelect }: { view: SpeciesView } & Select) {
  const { shown, more } = useFew(species, 5);
  return (
    <Section title="Species" aside={`${species.length} among ${int(living)} living`}>
      <div className="space-y-6">
        {shown.map((kind) => (
          <Kind key={kind.typical} kind={kind} species={species} onSelect={onSelect} />
        ))}
        {more}
      </div>
    </Section>
  );
}

function Suited({ says, kinds }: { says: string; kinds: Species[] }) {
  return kinds.length > 0 && (
    <p className="mt-1 flex flex-wrap items-center gap-1.5 text-mist">
      {says} {kinds.map((other) => <Swatch key={other.typical} {...other} />)}
    </p>
  );
}

function Kind({ kind, species, onSelect }: { kind: Species; species: Species[] } & Select) {
  const { typical, living, energy, diet, prey, known } = kind;
  const { shown, more } = useFew(kind.instincts, 5);
  return (
    <article>
      <h4 className="flex items-center gap-2 font-semibold">
        <Swatch {...kind} />
        {int(living)} {livingOf(diet).toLowerCase()}s
        <Button className="ml-auto !h-7 !px-2.5 text-xs" title="Follow a typical member" onClick={() => onSelect(typical)}>Follow one</Button>
      </h4>
      <p className="mt-0.5 tabular-nums text-mist">
        Energy {num(energy)}. In 100 turns: {num(diet.water)} from the water, {num(diet.prey)} from prey
      </p>
      <Suited says="Its mouth fits" kinds={species.filter((other) => prey.includes(other.typical))} />
      <Suited says="Its nose knows" kinds={species.filter((other) => known.includes(other.typical))} />
      <ul className="mt-2 space-y-1">
        {shown.map(({ says, share }) => (
          <li key={says} className="flex items-baseline justify-between gap-4">
            <span className="first-letter:uppercase">{says}</span>
            <span className="tabular-nums text-mist">{percent(share)}</span>
          </li>
        ))}
      </ul>
      {more}
    </article>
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
  const traits = Object.entries(genome.genes).filter(([, gene]) => gene.stats);
  return (
    <Section title="Traits" aside={drifted && `Change since turn ${int(genome.baseline_turn)}`}>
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
                <th className="py-1.5 text-left font-normal">{TRAITS[name]}</th>
                <td className="text-right font-semibold">{num(stats!.mean)}</td>
                {drifted && <td className="text-right">{formatDrift(drift, stats!.mean)}</td>}
                <td className="text-right text-mist">{num(stats!.min)} to {num(stats!.max)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </Section>
  );
}
