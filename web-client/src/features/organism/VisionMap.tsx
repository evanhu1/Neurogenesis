import { useState } from 'react';
import type { BrainState, VisionChannel, VisionSector } from '../../types';
import { Section } from '../../ui/controls';
import { words } from '../../ui/format';

const peripheral: VisionSector[] = [
  'Right', 'UpRight', 'Up', 'UpLeft', 'Left', 'DownLeft', 'Down', 'DownRight',
];
const channels: [VisionChannel, string][] = [
  ['Red', '#e8685f'], ['Green', '#4fae6c'], ['Blue', '#5b8cf0'], ['Shape', '#f1efec'],
];
type Reading = Record<VisionChannel, number>;

function sectorPath(index: number, inner: number) {
  const point = (r: number, side: number) => {
    const phi = ((index + side / 2) * Math.PI) / 4;
    return `${r * Math.cos(phi)} ${-r * Math.sin(phi)}`;
  };
  return `M${point(46, -1)} A46 46 0 0 0 ${point(46, 1)}
          L${point(inner, 1)} A${inner} ${inner} 0 0 1 ${point(inner, -1)} Z`;
}

export function VisionMap({ brain, halfAngle, fovea, range, sensed, interactionHalfAngle, reach }: {
  brain: BrainState;
  halfAngle: number;
  fovea: number;
  range: number;
  interactionHalfAngle: number;
  reach: number;
  sensed: boolean;
}) {
  const [active, setActive] = useState<VisionSector>('Forward');
  const inputs = new Map<VisionSector, Reading>();
  for (const input of brain.sensory) {
    if (input.receptor_type !== 'Vision') continue;
    const reading = inputs.get(input.sector) ?? { Red: 0, Green: 0, Blue: 0, Shape: 0 };
    reading[input.channel] = input.neuron.activation;
    inputs.set(input.sector, reading);
  }
  const inner = (fovea / halfAngle) * 46;
  const select = (sector: VisionSector) => {
    const { Red, Green, Blue } = inputs.get(sector)!;
    return {
      fill: `rgb(${[Red, Green, Blue].map((v) => Math.round(255 * v)).join(',')})`,
      stroke: active === sector ? '#f5e0a6' : '#49454d',
      strokeWidth: active === sector ? 2 : 0.8,
      onPointerEnter: () => setActive(sector),
      onClick: () => setActive(sector),
    };
  };
  const order = [...peripheral.keys()].sort((a, b) => Number(peripheral[a] === active) - Number(peripheral[b] === active));
  return (
    <Section title="Sight" aside={`${2 * halfAngle}° wide, ${range} units far`}>
      {!sensed ? <p className="text-mist">This organism has not sensed the world yet.</p> : (
        <div className="flex items-center gap-6">
          <svg viewBox="-49 -49 98 98" className="h-36 w-36 shrink-0" role="img" aria-label="What the organism sees in each direction">
            {order.map((index) => (
              <path key={peripheral[index]} d={sectorPath(index, inner)} {...select(peripheral[index])} />
            ))}
            <circle r={inner} {...select('Forward')} />
            <circle r={46 * interactionHalfAngle / halfAngle} fill="none" stroke="#f1efec"
              strokeDasharray="1.5 2.5" strokeWidth="1" pointerEvents="none" />
          </svg>
          <div className="min-w-0 flex-1">
            <h4 className="font-semibold">{words(active)}</h4>
            <dl className="mt-1.5 space-y-1.5">
              {channels.map(([channel, color]) => {
                const value = inputs.get(active)![channel];
                return (
                  <div key={channel} className="grid grid-cols-[3rem_1fr_2rem] items-center gap-2">
                    <dt className="text-mist">{channel}</dt>
                    <dd className="col-start-3 row-start-1 text-right tabular-nums">{value.toFixed(2)}</dd>
                    <div className="h-1.5 bg-ledge"><div className="h-full" style={{ width: `${Math.min(1, value) * 100}%`, background: color }} /></div>
                  </div>
                );
              })}
            </dl>
            <p className="mt-2.5 text-xs text-mist">Dotted ring: can eat or attack within {Number(reach.toFixed(2))} units</p>
          </div>
        </div>
      )}
    </Section>
  );
}
