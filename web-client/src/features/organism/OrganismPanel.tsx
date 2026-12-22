import type { ReactNode } from 'react';
import type { OrganismState } from '../../types';
import { Button, Chevron, CloseIcon, Facts } from '../../ui/controls';
import { int, num, words } from '../../ui/format';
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
      <header className="flex shrink-0 items-start gap-2 py-4 pl-5 pr-3">
        <div className="mr-auto min-w-0">
          <h2 className="text-lg font-semibold tabular-nums">Organism {focusedOrganismId}</h2>
          {ready && (
            <p className="flex items-center gap-2 tabular-nums text-mist">
              <span className="h-2.5 w-2.5 rounded-full" style={{ background: world.lineageColors[organism.species_id] }} />
              Lineage {organism.species_id}, generation {organism.generation}
            </p>
          )}
        </div>
        {ready && <SaveGenome world={world} organism={organism} />}
        <Button kind="bare" className="!px-2" aria-label="Stop following" title="Stop following (Esc)" onClick={world.defocusOrganism}><CloseIcon /></Button>
      </header>
      <div className="min-h-0 flex-1 space-y-8 overflow-y-auto px-5 pb-8 pt-2">
        {ready ? <Details world={world} organism={organism} snapshot={snapshot} /> : <p className="text-mist">Reading the organism…</p>}
      </div>
    </div>
  );
}

function Details({ world, organism, snapshot }: {
  world: WorldController;
  organism: OrganismState;
  snapshot: NonNullable<WorldController['snapshot']>;
}) {
  const { genome, brain } = organism;
  const mass = genome.lifecycle.body_mass, cost = snapshot.config.move_action_energy_cost;
  const lowEnergy = Math.fround(organism.energy - cost) < mass;
  return (
    <>
      <div className="space-y-3.5">
        <Meter label="Energy" value={organism.energy} max={mass + cost} color="bg-kelp"
          note={organism.reproduction_ready ? 'Ready to reproduce' : lowEnergy ? 'Can reproduce when full' : 'Has the energy to reproduce, but no room'} />
        <Meter label="Health" value={organism.health} max={organism.max_health} color="bg-ember" />
        <Meter label="Age" value={organism.age_turns} max={genome.lifecycle.max_organism_age} color="bg-sea" />
      </div>
      <Facts rows={[
        ['Last action', words(organism.last_action_taken)],
        ['Offspring', int(organism.reproductions_count)],
        ['Plants eaten', int(organism.plant_consumptions_count)],
        ['Animals eaten', int(organism.prey_consumptions_count)],
      ]} />
      <BrainView organism={organism} activeActionNeuronId={world.activeActionNeuronId} />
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
            ['Hidden neurons', int(genome.topology.num_neurons)],
            ['Inherited connections', int(genome.brain.edges.length)],
            ['Active connections', int(brain.synapse_count)],
            ['Recurrent connections', genome.topology.recurrent_inputs ? 'Allowed' : 'Off'],
            ['Body mass', int(mass)],
            ['Vision range', num(genome.topology.vision_distance)],
            ['Maximum age', int(genome.lifecycle.max_organism_age)],
            ['Age of maturity', int(genome.lifecycle.age_of_maturity)],
            ['Learning rate', num(genome.plasticity.hebb_eta_gain)],
            ['Memory trace', num(genome.plasticity.eligibility_retention)],
            ['Position', organism.position.map(v => v.toFixed(1)).join(', ')],
          ]} />
        </div>
      </details>
    </>
  );
}
