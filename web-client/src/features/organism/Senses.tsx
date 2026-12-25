import { CELLS, CUES, type Cue, type OrganismState } from '../../types';
import { CUE_COLORS } from '../../ui/colors';
import { Bar, Section } from '../../ui/controls';
import { words } from '../../ui/format';

const FELT = {
  WantPrey: { sense: 'Prey', who: 'Neighbor its mouth picks', none: 'No prey close enough to smell.' },
  WantScent: { sense: 'Scent', who: 'Neighbor its nose picks', none: 'Nobody close enough to smell.' },
} as const;

function Level({ name, value, signed = true, color }: { name: string; value: number; signed?: boolean; color?: string }) {
  return (
    <div className="grid grid-cols-[7rem_1fr_2.25rem] items-center gap-2.5 tabular-nums">
      <dt>{name}</dt>
      <dd><Bar value={value} signed={signed} color={color} /></dd>
      <dd className="text-right text-mist">{value.toFixed(2)}</dd>
    </div>
  );
}

function Felt({ cue, organism: { cues, senses, drives, age_turns } }: { cue: Cue; organism: OrganismState }) {
  const { sense, who, none } = FELT[cue];
  return (
    <div>
      <h4 className="mb-1.5 flex items-center gap-2">
        <span className="h-2 w-2 rounded-full" style={{ background: CUE_COLORS[cue] }} />{who}
      </h4>
      {cues[cue].some(Boolean) ? (
        <dl className="space-y-2">
          <Level name="Smell" value={senses[sense]} signed={false} />
          <Level name="Toward it" value={drives[cue]} color={CUE_COLORS[cue]} />
        </dl>
      ) : <p className="text-mist">{age_turns ? none : 'Just born, it has yet to smell anything.'}</p>}
    </div>
  );
}

export function Senses({ organism }: { organism: OrganismState }) {
  return (
    <>
      <Section title="What it feels">
        <div className="space-y-4">
          {CUES.map((cue) => <Felt key={cue} cue={cue} organism={organism} />)}
        </div>
        <p className="mt-2.5 text-xs text-mist">Its mouth and its nose each pick the neighbor whose skin suits them best. Closer ones count for more. A bar to the right pulls it toward that neighbor, and one to the left drives it away.</p>
      </Section>
      <Section title="Memory">
        <dl className="space-y-2">
          {CELLS.map((cell) => <Level key={cell} name={words(cell)} value={organism.senses[cell]} />)}
        </dl>
        <p className="mt-2.5 text-xs text-mist">Cells carry a value to the next turn. They are its memory.</p>
      </Section>
    </>
  );
}
