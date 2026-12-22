import type { ReactNode } from 'react';
import type { OrganismState } from '../../types';
import { Button, Chevron, CloseIcon, Facts, Section } from '../../ui/controls';
import { int, num, percent } from '../../ui/format';
import { lineageColor } from '../../ui/lineageColors';
import { founderStatus } from '../sim/founders';
import type { WorldController } from '../sim/hooks/useWorld';
import { BrainView } from './BrainView';
import { VisionMap } from './VisionMap';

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
          <h2 className="mr-auto text-lg font-semibold tabular-nums">Organism {focusedOrganismId}</h2>
          {ready && <SaveGenome world={world} organism={organism} />}
          <Button kind="bare" className="!px-2" aria-label="Stop following" title="Stop following (Esc)" onClick={world.defocusOrganism}><CloseIcon /></Button>
        </div>
        {ready && (
          <p className="mt-1 flex items-center gap-2 pr-2 tabular-nums text-mist">
            <span className="h-3 w-3 rounded-sm" style={{ background: lineageColor(world.lineageSlots[organism.species_id]) }} />
            Lineage {organism.species_id}, generation {organism.generation}
            <button type="button" className="ml-auto underline underline-offset-2 hover:text-foam" title="Follow another member of this lineage"
              onClick={() => world.focusLineage(organism.species_id)}>Next member</button>
          </p>
        )}
      </header>
      <div className="min-h-0 flex-1 space-y-8 overflow-y-auto px-5 pb-8 pt-2">
        {ready ? <Details organism={organism} snapshot={snapshot} /> : <p className="text-mist">Reading the organism…</p>}
      </div>
    </div>
  );
}

function Motors({ organism }: { organism: OrganismState }) {
  const command = organism.last_motors;
  const actions = [command.mouth, command.reproduce && 'Split'].filter(Boolean);
  const resting = !(command.thrust || command.yaw || command.pitch || actions.length);
  const status = !organism.age_turns ? 'No turns yet' : resting ? 'Resting' : actions.join(' · ');
  return (
    <Section title="Motor outputs" aside={status}>
      <div className="space-y-1.5 tabular-nums">
        {organism.brain.action.map(({ action_type: motor, activation: drive }) => {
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
                <span className={drive < 0 ? 'absolute h-full bg-ember' : 'absolute h-full bg-sea'}
                  style={{ left: `${signed ? 50 + Math.min(0, drive) * 50 : 0}%`, width: `${magnitude * (signed ? 50 : 100)}%` }} />
              </div>
              <span className="text-right text-mist">{drive !== 0 && direction} {percent(magnitude)}</span>
            </div>
          );
        })}
      </div>
      <p className="mt-2 text-xs text-mist">Mouth and reproduction show the chance of an attempt this turn. A split also needs energy and space.</p>
    </Section>
  );
}

function Details({ organism, snapshot }: {
  organism: OrganismState;
  snapshot: NonNullable<WorldController['snapshot']>;
}) {
  const { genome, brain } = organism;
  const mass = genome.lifecycle.body_mass, cost = snapshot.config.motor_energy_cost;
  const lowEnergy = Math.fround(organism.energy - cost) < mass;
  return (
    <>
      <div className="space-y-3.5">
        <Meter label="Energy" value={organism.energy} max={mass + cost} color="bg-kelp"
          note={organism.reproduction_ready ? 'Ready to reproduce' : lowEnergy ? 'Can reproduce when full' : 'Has the energy to reproduce, but no room'} />
        <Meter label="Health" value={organism.health} max={organism.max_health} color="bg-sea" />
        <Meter label="Age" value={organism.age_turns} max={genome.lifecycle.max_organism_age} color="bg-mist" />
      </div>
      <Facts rows={[
        ['Offspring', int(organism.reproductions_count)],
        ['Plants eaten', int(organism.plant_consumptions_count)],
        ['Animals eaten', int(organism.prey_consumptions_count)],
      ]} />
      <Motors organism={organism} />
      <BrainView organism={organism} />
      <VisionMap brain={brain}
        halfAngle={snapshot.vision_half_angle_deg} fovea={snapshot.fovea_half_angle_deg}
        interactionHalfAngle={snapshot.interaction_half_angle_deg} reach={snapshot.interaction_reach}
        range={genome.topology.vision_distance} sensed={organism.age_turns > 0} />
      <details className="group">
        <summary className="flex cursor-pointer list-none items-center justify-between text-base font-semibold">
          Genome <span className="text-mist transition-transform group-open:rotate-180"><Chevron /></span>
        </summary>
        <div className="mt-2.5">
          <Facts rows={[
            ['Hidden neurons', int(genome.brain.inter.length)],
            ['Inherited connections', int(genome.brain.edges.length)],
            ['Active connections', int(brain.synapse_count)],
            ['Recurrent connections', genome.topology.recurrent_inputs ? 'Allowed' : 'Off'],
            ['Body mass', int(mass)],
            ['Vision range', num(genome.topology.vision_distance)],
            ['Maximum age', int(genome.lifecycle.max_organism_age)],
            ['Learning rate', num(genome.plasticity.hebb_eta_gain)],
            ['Memory trace', num(genome.plasticity.eligibility_retention)],
            ['Position', organism.position.map(v => v.toFixed(1)).join(', ')],
          ]} />
        </div>
      </details>
    </>
  );
}
