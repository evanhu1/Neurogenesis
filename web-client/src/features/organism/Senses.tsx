import { CELLS, CUES, type Cell, type Cue, type OrganismState, type Sense } from '../../types';
import { CUE_COLORS } from '../../ui/colors';
import { Bar, Section } from '../../ui/controls';
import { words } from '../../ui/format';

const RADIUS = 44;
const facts: Record<Exclude<Sense, Cell | 'Always'>, string> = {
  Prey: 'Fits its mouth',
  Danger: 'Has a mouth that fits it',
};

function Compass({ cues }: Pick<OrganismState, 'cues'>) {
  return (
    <svg viewBox="-52 -52 104 104" className="h-32 w-32 shrink-0" role="img"
      aria-label="Which side each cue comes from, as the organism faces it. Above and below are up and down. A longer line is a stronger cue.">
      <circle r={RADIUS} fill="none" stroke="#49454d" strokeWidth="0.8" />
      <path d="M-3 0H3M0 -3V3" stroke="#49454d" strokeWidth="0.8" />
      {CUES.map((cue) => {
        const [right, up] = cues[cue];
        const strength = Math.hypot(right, up), reach = RADIUS / Math.sqrt(strength);
        return strength > 0 && (
          <line key={cue} x2={right * reach} y2={-up * reach} stroke={CUE_COLORS[cue]} strokeWidth="4" strokeLinecap="round" />
        );
      })}
    </svg>
  );
}

function Level({ name, value, color }: { name: Cue | Cell; value: number; color?: string }) {
  return (
    <div className="grid grid-cols-[5rem_1fr_2.25rem] items-center gap-2.5 tabular-nums">
      <dt>{words(name)}</dt>
      <dd><Bar value={value} signed color={color} /></dd>
      <dd className="text-right text-mist">{value.toFixed(2)}</dd>
    </div>
  );
}

export function Senses({ organism: { cues, senses, drives } }: { organism: OrganismState }) {
  return (
    <>
      <Section title="Cues and wants">
        <div className="flex items-center gap-5">
          <div>
            <Compass cues={cues} />
            <p className="mt-1 text-center text-xs text-mist">Side it comes from</p>
          </div>
          <dl className="min-w-0 flex-1 space-y-2">
            {CUES.map((cue) => <Level key={cue} name={cue} value={drives[cue]} color={CUE_COLORS[cue]} />)}
          </dl>
        </div>
        <p className="mt-2.5 text-xs text-mist">Red, green and blue are scents. Near is its nearest neighbor. A longer line is a stronger cue. A want to the right turns the organism toward the cue. A want to the left turns it away.</p>
      </Section>
      <Section title="Its nearest neighbor">
        {cues.WantNear.some(Boolean) ? (
          <dl className="space-y-2">
            {(Object.entries(facts) as [Sense, string][]).map(([sense, label]) => (
              <div key={sense} className="grid grid-cols-[11rem_1fr] items-center gap-2.5" title={senses[sense].toFixed(2)}>
                <dt>{label}</dt>
                <dd><Bar value={senses[sense]} /></dd>
              </div>
            ))}
          </dl>
        ) : <p className="text-mist">None close enough to feel.</p>}
      </Section>
      <Section title="Memory">
        <dl className="space-y-2">
          {CELLS.map((cell) => <Level key={cell} name={cell} value={senses[cell]} />)}
        </dl>
        <p className="mt-2.5 text-xs text-mist">Cells carry a value to the next turn. They are its memory.</p>
      </Section>
    </>
  );
}
