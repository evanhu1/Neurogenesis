import type { ReactNode } from 'react';
import { MOTORS, type OrganismState } from '../../types';
import { Button, Chevron, CloseIcon, Facts, Section } from '../../ui/controls';
import type { Deed } from '../../ui/diary';
import { clockTime, int, num, percent, traitLabel } from '../../ui/format';
import { INTENTS, intentOf, isHunter } from '../../ui/intent';
import { founderStatus } from '../sim/founders';
import type { WorldController } from '../sim/hooks/useWorld';
import { BrainView } from './BrainView';
import { Senses } from './Senses';

function Meter({ label, value, max, color, note }: {
  label: string; value: number; max: number; color: string; note?: ReactNode;
}) {
  return (
    <div>
      <div className="flex items-baseline justify-between gap-3">
        <span>{label}</span>
        <span className="tabular-nums"><span className="font-semibold">{int(value)}</span><span className="text-mist"> of {int(max)}</span></span>
      </div>
      <div className="mt-1 h-1.5 bg-ledge">
        <div className={`h-full ${color}`} style={{ width: `${Math.max(0, Math.min(1, value / max)) * 100}%` }} />
      </div>
      {note && <p className="mt-1 text-xs text-mist">{note}</p>}
    </div>
  );
}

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
          <h2 className="mr-auto text-lg font-semibold tabular-nums">
            {!ready ? 'Organism' : isHunter(organism) ? 'Hunter' : 'Grazer'} {focusedOrganismId}
          </h2>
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

function Motors({ organism }: { organism: OrganismState }) {
  const command = organism.last_motors;
  const actions = [command.mouth, command.reproduce && 'Breed'].filter(Boolean);
  const resting = !(command.thrust || command.yaw || command.pitch || actions.length);
  const status = !organism.age_turns ? 'No turns yet' : resting ? 'Resting' : actions.join(' · ');
  return (
    <Section title="Motor outputs" aside={status}>
      <div className="space-y-1.5 tabular-nums">
        {MOTORS.map((motor, index) => {
          const drive = organism.drives[index];
          const signed = motor === 'Yaw' || motor === 'Pitch' || motor === 'Mouth';
          const direction = motor === 'Yaw' ? (drive > 0 ? 'right' : 'left')
            : motor === 'Pitch' ? (drive > 0 ? 'up' : 'down')
            : motor === 'Mouth' ? (drive > 0 ? 'eat' : 'attack') : '';
          const magnitude = Math.abs(drive);
          return (
            <div key={motor} className="grid grid-cols-[5.25rem_1fr_6.25rem] items-center gap-2">
              <span>{motor}</span>
              <div className="relative h-1.5 bg-ledge">
                {signed && <span className="absolute -inset-y-0.5 left-1/2 w-px bg-mist" />}
                <span className={drive < 0 ? 'absolute h-full bg-ember' : 'absolute h-full bg-foam'}
                  style={{ left: `${signed ? 50 + Math.min(0, drive) * 50 : 0}%`, width: `${magnitude * (signed ? 50 : 100)}%` }} />
              </div>
              <span className="text-right text-mist">{drive !== 0 && direction} {percent(magnitude)}</span>
            </div>
          );
        })}
      </div>
      <p className="mt-2 text-xs text-mist">Mouth and reproduction show the chance of an attempt this turn. Breeding also needs energy, and a willing partner close by. An organism with twice that energy can bud alone.</p>
    </Section>
  );
}

function Diary({ deeds, running }: { deeds: Deed[]; running: boolean }) {
  return (
    <Section title="Diary" aside="Newest first">
      <ol className="h-44 space-y-1.5 overflow-y-auto tabular-nums">
        {deeds.map(({ says, times, hour, first }) => (
          <li key={`${says} ${first}`} className="flex gap-3">
            <span className="text-mist">{clockTime(hour)}</span>
            <span>{says}</span>
            {times > 1 && <span className="ml-auto text-mist">{times} times</span>}
          </li>
        ))}
        {!deeds.length && <li className="text-mist">{running ? 'Nothing to tell yet.' : 'Run the world to see what it does.'}</li>}
      </ol>
    </Section>
  );
}

function Details({ organism, diary, running }: { organism: OrganismState; diary: Deed[]; running: boolean }) {
  const { lifecycle, network, reserve, instincts } = organism;
  return (
    <>
      <div className="space-y-3.5">
        <Meter label="Energy" value={organism.energy} max={reserve} color="bg-foam"
          note={organism.reproduction_ready ? 'Ready to breed' : organism.energy < reserve ? 'Can breed when full' : 'Calling for a partner'} />
        <Meter label="Health" value={organism.health} max={organism.max_health} color="bg-foam" />
        <Meter label="Stamina" value={100 * organism.stamina} max={100} color="bg-foam" />
        <Meter label="Food in the gut" value={organism.gut} max={organism.max_health} color="bg-foam" />
        <Meter label="Age" value={organism.age_turns} max={lifecycle.max_organism_age} color="bg-foam" />
      </div>
      <Facts rows={[
        ['Offspring', int(organism.reproductions_count)],
        ['Bites of plankton', int(organism.plant_consumptions_count)],
        ['Bites of flesh', int(organism.prey_consumptions_count)],
      ]} />
      <Diary deeds={diary} running={running} />
      {instincts.length > 0 && (
        <Section title="Instincts" aside="Lit while they act">
          <ul className="space-y-1.5">
            {instincts.map(({ says, force }) => (
              <li key={says} className="flex items-center justify-between gap-4">
                <span className={`transition-colors first-letter:uppercase ${force > 0.1 ? '' : 'text-mist'}`}>{says}</span>
                <span className="h-1.5 w-12 shrink-0 bg-ledge">
                  <span className="block h-full bg-foam transition-[width]" style={{ width: `${100 * force}%` }} />
                </span>
              </li>
            ))}
          </ul>
        </Section>
      )}
      <Senses organism={organism} />
      <Motors organism={organism} />
      {network && <BrainView id={organism.id} network={network} />}
      <details className="group">
        <summary className="flex cursor-pointer list-none items-center justify-between text-base font-semibold">
          Genome <span className="text-mist transition-transform group-open:rotate-180"><Chevron /></span>
        </summary>
        <div className="mt-2.5">
          <Facts rows={[
            ...organism.traits.map(({ name, value }) => [traitLabel(name), num(value)] satisfies [string, string]),
            ...(network ? [['Active connections', int(network.synapse_count)] satisfies [string, string]] : []),
            ['Position', organism.position.map(v => v.toFixed(1)).join(', ')],
          ]} />
        </div>
      </details>
    </>
  );
}
