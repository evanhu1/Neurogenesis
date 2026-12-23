import { MOTORS, SIGNALS, type OrganismState, type Signal } from '../../types';
import { Section } from '../../ui/controls';
import { SIGNAL_COLORS } from '../../ui/intent';

const RADIUS = 44;
const names: Record<Signal, string> = {
  Food: 'Food', Mate: 'Mates', Kin: 'Own kind', Threat: 'Threats', Light: 'Light',
};

function Compass({ smells }: Pick<OrganismState, 'smells'>) {
  return (
    <svg viewBox="-49 -49 98 98" className="h-32 w-32 shrink-0" role="img"
      aria-label="Where each signal comes from, as the organism faces it. Above and below are up and down.">
      <circle r={RADIUS} fill="none" stroke="#49454d" strokeWidth="0.8" />
      <circle r={RADIUS / 2} fill="none" stroke="#49454d" strokeDasharray="1.5 2.5" strokeWidth="0.8" />
      {SIGNALS.map((signal, i) => {
        const { ahead, right, up } = smells[i];
        const side = Math.hypot(right, up);
        const strength = Math.hypot(side, ahead);
        if (strength < 0.03) return null;
        const angle = (RADIUS * Math.atan2(side, ahead)) / Math.PI / (side || 1);
        return (
          <circle key={signal} cx={right * angle} cy={-up * angle} r={2 + 6 * strength}
            fill={SIGNAL_COLORS[signal]} fillOpacity="0.85" stroke="#1c1b1e" />
        );
      })}
    </svg>
  );
}

export function Senses({ organism }: { organism: OrganismState }) {
  return (
    <Section title="Senses and wants" aside="Left is smell, right is want">
      <div className="flex items-center gap-5">
        <div>
          <Compass smells={organism.smells} />
          <p className="mt-1 text-center text-xs text-mist">Center is ahead</p>
        </div>
        <dl className="min-w-0 flex-1 space-y-2">
          {SIGNALS.map((signal, i) => {
            const want = organism.drives[MOTORS.length + i];
            const color = SIGNAL_COLORS[signal];
            return (
              <div key={signal} className="grid grid-cols-[4rem_2.5rem_1fr] items-center gap-2.5">
                <dt className="truncate">{names[signal]}</dt>
                <dd className="h-1.5 bg-ledge" title={`Smells at ${organism.smells[i].level.toFixed(2)}`}>
                  <div className="h-full" style={{ width: `${100 * organism.smells[i].level}%`, background: color }} />
                </dd>
                <dd className="relative h-1.5 bg-ledge" title={`${want < 0 ? 'Avoids' : 'Seeks'} at ${Math.abs(want).toFixed(2)}`}>
                  <span className="absolute -inset-y-0.5 left-1/2 w-px bg-mist" />
                  <span className={`absolute h-full ${want < 0 ? 'bg-ember' : 'bg-foam'}`}
                    style={{ left: `${50 + Math.min(0, want) * 50}%`, width: `${Math.abs(want) * 50}%` }} />
                </dd>
              </div>
            );
          })}
        </dl>
      </div>
      <p className="mt-2.5 text-xs text-mist">A want to the right of the line pulls the organism in. To the left, it pushes the organism away.</p>
    </Section>
  );
}
