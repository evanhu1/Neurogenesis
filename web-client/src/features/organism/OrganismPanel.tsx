import type { OrganismState } from '../../types';
import { Bar, Button, Chevron, CloseIcon, Facts, Section, Swatch } from '../../ui/controls';
import type { Deed } from '../../ui/diary';
import { int, num, percent, TRAITS } from '../../ui/format';
import { INTENTS, intentOf, nameOf, wound } from '../../ui/intent';
import { founderStatus } from '../sim/founders';
import type { WorldController } from '../sim/hooks/useWorld';
import { BrainView } from './BrainView';
import { Senses } from './Senses';

function SaveGenome({ world, organism }: { world: WorldController; organism: OrganismState }) {
  const live = world.isRunning || world.pending != null;
  const { full, saved, canSave } = founderStatus(world.founderPool, organism, live);
  return (
    <Button disabled={!canSave} onClick={world.saveFounder}
      title={live ? 'Pause to save this genome' : full ? 'Remove a saved genome from the world menu first'
        : 'Keep this genome in your browser, to start a new world from it'}>
      {saved ? 'Genome saved' : 'Save genome'}
    </Button>
  );
}

export function OrganismPanel({ world }: { world: WorldController }) {
  const { focusedOrganism: organism, focusedOrganismId, snapshot } = world;
  const ready = organism && organism.id === focusedOrganismId && snapshot;
  return (
    <div className="flex h-full flex-col">
      <header className="shrink-0 pb-4 pl-5 pr-3 pt-4">
        <div className="flex items-center gap-2">
          {ready && <Swatch {...organism} />}
          <h2 className="mr-auto text-lg font-semibold tabular-nums">{ready ? nameOf(organism) : `Organism ${focusedOrganismId}`}</h2>
          {ready && <SaveGenome world={world} organism={organism} />}
          <Button kind="bare" className="!px-2" aria-label="Stop following" title="Stop following (Esc)" onClick={world.defocusOrganism}><CloseIcon /></Button>
        </div>
        {ready && (
          <p className="mt-1 flex items-center gap-2 tabular-nums text-mist">
            <Doing organism={organism} /> Generation {organism.generation}
          </p>
        )}
      </header>
      <div className="min-h-0 flex-1 space-y-8 overflow-y-auto px-5 pb-8 pt-2">
        {ready ? <Details organism={organism} diary={world.diary} running={world.isRunning} /> : <p className="text-mist">Reading the organism…</p>}
      </div>
    </div>
  );
}

function Doing({ organism }: { organism: OrganismState }) {
  const { label, color } = INTENTS[intentOf(organism)];
  return (
    <span className="flex items-center gap-2 text-foam">
      <span className="h-2 w-2 rounded-full" style={{ background: color }} />{label}
    </span>
  );
}

function Energy({ organism: { energy, motors: { ripe } } }: { organism: OrganismState }) {
  return (
    <div>
      <div className="mb-1 flex items-baseline justify-between gap-3">
        <span>Energy</span>
        <span className="tabular-nums"><span className="font-semibold">{int(energy)}</span><span className="text-mist"> of {int(ripe)}</span></span>
      </div>
      <Bar value={energy / ripe} />
      <p className="mt-1 text-xs text-mist">Its energy is its size. When the bar is full, it divides in two, if there is room behind it.</p>
    </div>
  );
}

function Motors({ motors: { thrust, turn: [right, up] } }: Pick<OrganismState, 'motors'>) {
  const rows = [
    ['Thrust', thrust, ''],
    ['Turn', right, right > 0 ? 'right' : 'left'],
    ['Tilt', up, up > 0 ? 'up' : 'down'],
  ] as const;
  return (
    <Section title="Motor outputs">
      <div className="space-y-1.5 tabular-nums">
        {rows.map(([motor, value, way]) => (
          <div key={motor} className="grid grid-cols-[5.25rem_1fr_6.25rem] items-center gap-2">
            <span>{motor}</span>
            <Bar value={value} signed={way !== ''} />
            <span className="text-right text-mist">{value !== 0 && way} {percent(Math.abs(value))}</span>
          </div>
        ))}
      </div>
    </Section>
  );
}

function Diary({ deeds, running }: { deeds: Deed[]; running: boolean }) {
  return (
    <Section title="Diary" aside="Newest first">
      <ol className="h-44 space-y-1.5 overflow-y-auto tabular-nums">
        {deeds.map(({ says, turns, first }) => (
          <li key={`${says} ${first}`} className="flex gap-3">
            <span className="text-mist">{int(first)}</span>
            <span>{says}</span>
            {turns > 1 && <span className="ml-auto text-mist">{int(turns)} turns</span>}
          </li>
        ))}
        {!deeds.length && <li className="text-mist">{running ? 'Nothing to tell yet.' : 'Run the world to see what it does.'}</li>}
      </ol>
    </Section>
  );
}

function Details({ organism, diary, running }: { organism: OrganismState; diary: Deed[]; running: boolean }) {
  const { instincts } = organism;
  return (
    <>
      <Energy organism={organism} />
      <Facts rows={[
        ['Lost to bites this turn', organism.bitten > 0 ? `${num(organism.bitten)} energy, ${percent(wound(organism))}` : 'None'],
        ['Bites of plankton', int(organism.plankton)],
        ['Bites of remains', int(organism.remains)],
        ['Bites of prey', int(organism.prey)],
        ['Offspring', int(organism.reproductions_count)],
        ['Age', `${int(organism.age_turns)} turns`],
      ]} />
      <Diary deeds={diary} running={running} />
      {instincts.length > 0 && (
        <Section title="Instincts" aside="Lit while they act">
          <ul className="space-y-1.5">
            {instincts.map(({ says, force }) => (
              <li key={says} className="flex items-center justify-between gap-4">
                <span className={`transition-colors first-letter:uppercase ${force > 0.1 ? '' : 'text-mist'}`}>{says}</span>
                <span className="w-12 shrink-0"><Bar value={force} /></span>
              </li>
            ))}
          </ul>
        </Section>
      )}
      <Senses organism={organism} />
      <Motors motors={organism.motors} />
      <BrainView organism={organism} />
      <details className="group">
        <summary className="flex cursor-pointer list-none items-center justify-between text-base font-semibold">
          Traits <span className="text-mist transition-transform group-open:rotate-180"><Chevron /></span>
        </summary>
        <div className="mt-2.5">
          <Facts rows={[
            ...organism.traits.map(({ name, value }) => [TRAITS[name], num(value)] satisfies [string, string]),
            ['Position', organism.position.map(v => v.toFixed(1)).join(', ')],
          ]} />
        </div>
      </details>
    </>
  );
}
