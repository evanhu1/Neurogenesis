import { useState } from 'react';
import type { BrainState, VisionChannel, VisionSector } from '../../types';

const peripheral: VisionSector[] = [
  'Right', 'UpRight', 'Up', 'UpLeft', 'Left', 'DownLeft', 'Down', 'DownRight',
];
const channels: VisionChannel[] = ['Red', 'Green', 'Blue', 'Shape'];
type Reading = Record<VisionChannel, number>;

function sectorPath(index: number, inner: number) {
  const point = (r: number, side: number) => {
    const phi = ((index + side / 2) * Math.PI) / 4;
    return `${r * Math.cos(phi)} ${-r * Math.sin(phi)}`;
  };
  return `M${point(46, -1)} A46 46 0 0 0 ${point(46, 1)}
          L${point(inner, 1)} A${inner} ${inner} 0 0 1 ${point(inner, -1)} Z`;
}

// An equidistant polar projection looking along the animal's nose, with
// the top of its head up. Read real activations including opacity and range
// attenuation, which may predate the rotation on this tick.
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
    const value = inputs.get(sector)!;
    const rgb = [value.Red, value.Green, value.Blue].map((v) => Math.round(255 * v));
    return {
      fill: `rgb(${rgb.join(',')})`,
      stroke: active === sector ? '#27d8bd' : '#75909b',
      strokeWidth: active === sector ? 2 : 0.7,
      onPointerEnter: () => setActive(sector),
      onClick: () => setActive(sector),
    };
  };
  return (
    <div className="flex items-center gap-3 rounded-xl border border-line bg-void px-2 py-1.5">
      <svg viewBox="-50 -50 100 100" className="h-24 w-24 shrink-0 cursor-crosshair" role="img" aria-label="Visual inputs by direction">
        {peripheral.map((name, index) => (
          <path key={name} d={sectorPath(index, inner)} {...select(name)}><title>{name}</title></path>
        ))}
        <circle r={inner} {...select('Forward')}><title>Forward</title></circle>
        <circle r={46 * interactionHalfAngle / halfAngle} fill="none" stroke="#ffc45c"
          strokeDasharray="2 2" strokeWidth="1.3" pointerEvents="none" />
      </svg>
      <div className="min-w-0 flex-1 space-y-1">
        <div className="text-xs font-medium">{2 * halfAngle}° vision · {range} units</div>
        <div className="flex items-center gap-1 text-[11px] text-ink/75">
          <span className="inline-block w-3 border-t-2 border-dashed border-[#d09531]" />
          {2 * interactionHalfAngle}° eat / attack · {reach} units
        </div>
        {sensed ? (
          <>
            <label className="block text-[11px] text-ink/75">Last input
              <select className="ml-1 rounded bg-transparent text-ink" value={active}
                onChange={(e) => setActive(e.target.value as VisionSector)}>
                {(['Forward', ...peripheral] as const).map((name) =>
                  <option key={name} value={name}>{name}</option>,
                )}
              </select>
            </label>
            <dl className="grid grid-cols-2 gap-x-2 gap-y-0.5 text-[11px]">
              {channels.map((channel) => (
                <div key={channel} className="flex justify-between">
                  <dt className="text-ink/70">{channel}</dt>
                  <dd className="font-mono">{inputs.get(active)![channel].toFixed(2)}</dd>
                </div>
              ))}
            </dl>
          </>
        ) : <p className="text-xs leading-5 text-ink/65">Waiting for the first decision.</p>}
      </div>
    </div>
  );
}
