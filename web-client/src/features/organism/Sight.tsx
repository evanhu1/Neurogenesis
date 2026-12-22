import { useState } from 'react';
import type { BrainState, VisionChannel, VisualReceptor } from '../../types';
import { Section } from '../../ui/controls';

const channels: [VisionChannel, string][] = [
  ['Red', '#e8685f'], ['Green', '#4fae6c'], ['Blue', '#5b8cf0'],
];
type Reading = Record<VisionChannel, number>;

const RADIUS = 46;
const MIN_SPOT = 4;

function place({ axis: [forward, up, right] }: VisualReceptor) {
  const angle = Math.acos(Math.max(-1, Math.min(1, forward)));
  const side = Math.hypot(up, right);
  const r = (RADIUS * angle) / Math.PI;
  return side < 1e-6 ? { cx: r, cy: 0 } : { cx: (r * right) / side, cy: (-r * up) / side };
}

function halfAngle(focus: number) {
  return Math.acos(Math.max(-1, 1 - Math.LN2 / Math.max(focus, 1e-6)));
}

export function Sight({ brain, receptors, range, sensed }: {
  brain: BrainState;
  receptors: VisualReceptor[];
  range: number;
  sensed: boolean;
}) {
  const [selected, setActive] = useState(0);
  const active = selected < receptors.length ? selected : 0;
  const readings: Reading[] = receptors.map(() => ({ Red: 0, Green: 0, Blue: 0 }));
  for (const input of brain.sensory) {
    if (input.receptor_type === 'Vision') readings[input.receptor][input.channel] = input.neuron.activation;
  }
  const spots = receptors.map((receptor, index) => ({ index, ...place(receptor), angle: halfAngle(receptor.focus) }))
    .sort((a, b) => b.angle - a.angle);
  const current = receptors[active];
  const width = current && Math.round((halfAngle(current.focus) * 360) / Math.PI);
  return (
    <Section title="Sight" aside={`${receptors.length} ${receptors.length === 1 ? 'receptor' : 'receptors'}, ${range} units far`}>
      {!receptors.length ? <p className="text-mist">This organism is blind.</p>
        : !sensed ? <p className="text-mist">This organism has not sensed the world yet.</p> : (
        <div className="flex items-center gap-6">
          <svg viewBox="-49 -49 98 98" className="h-36 w-36 shrink-0" role="img"
            aria-label="Where each receptor points, with ahead at the center and behind at the rim">
            <clipPath id="sight-field"><circle r={RADIUS} /></clipPath>
            <circle r={RADIUS} fill="none" stroke="#49454d" strokeWidth="0.8" />
            <circle r={RADIUS / 2} fill="none" stroke="#49454d" strokeDasharray="1.5 2.5" strokeWidth="0.8" />
            <g clipPath="url(#sight-field)">
              {spots.map(({ index, cx, cy, angle }) => {
                const { Red, Green, Blue } = readings[index];
                const everywhere = angle >= Math.PI;
                return (
                  <circle key={index} cx={everywhere ? 0 : cx} cy={everywhere ? 0 : cy}
                    r={Math.max(MIN_SPOT, (RADIUS * angle) / Math.PI)}
                    fill={`rgb(${[Red, Green, Blue].map((v) => Math.round(255 * v)).join(',')})`} fillOpacity="0.75"
                    stroke={index === active ? '#f5e0a6' : '#aea9ae'} strokeWidth={index === active ? 2 : 0.8}
                    onPointerEnter={() => setActive(index)} onClick={() => setActive(index)} />
                );
              })}
            </g>
          </svg>
          <div className="min-w-0 flex-1">
            <h4 className="font-semibold">Receptor {active + 1}</h4>
            <p className="text-xs text-mist">Focus {current.focus.toFixed(2)}, {width === 360 ? 'senses all around' : `${width}° wide`}</p>
            <dl className="mt-1.5 space-y-1.5">
              {channels.map(([channel, color]) => {
                const value = readings[active][channel];
                return (
                  <div key={channel} className="grid grid-cols-[3rem_1fr_2rem] items-center gap-2">
                    <dt className="text-mist">{channel}</dt>
                    <dd className="col-start-3 row-start-1 text-right tabular-nums">{value.toFixed(2)}</dd>
                    <div className="h-1.5 bg-ledge"><div className="h-full" style={{ width: `${value * 100}%`, background: color }} /></div>
                  </div>
                );
              })}
            </dl>
            <p className="mt-2.5 text-xs text-mist">Center is ahead, rim is behind</p>
          </div>
        </div>
      )}
    </Section>
  );
}
