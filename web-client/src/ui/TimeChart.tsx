import { useState, type PointerEvent } from 'react';
import { int } from './format';

export type Series = { name: string; color: string; values: (number | null)[] };

const W = 100, H = 100;

export function TimeChart({ title, note, series, turns, format, current, shadeFrom }: {
  title: string;
  note?: string;
  series: Series[];
  turns: number[];
  format: (value: number | null) => string;
  current?: string;
  shadeFrom?: number;
}) {
  const [hover, setHover] = useState<number | null>(null);
  const last = turns.length - 1;
  const at = hover != null && hover <= last ? hover : null;
  const max = Math.max(...series.flatMap(s => s.values.map(v => v ?? 0))) || 1;
  const first = turns[0], span = turns[last] - first || 1;
  const x = (i: number) => ((turns[i] - first) / span) * W;
  const y = (v: number) => H - (v / max) * H;
  const path = (values: (number | null)[]) => {
    let d = '', pen = 'M';
    values.forEach((v, i) => {
      if (v == null) { pen = 'M'; return; }
      d += `${pen}${x(i).toFixed(2)} ${y(v).toFixed(2)}`;
      pen = 'L';
    });
    return d;
  };
  const move = (e: PointerEvent) => {
    const box = e.currentTarget.getBoundingClientRect();
    const turn = first + ((e.clientX - box.left) / box.width) * span;
    let best = 0;
    turns.forEach((t, i) => { if (Math.abs(t - turn) < Math.abs(turns[best] - turn)) best = i; });
    setHover(best);
  };
  return (
    <figure>
      <figcaption className="flex items-baseline justify-between gap-3">
        <span>{title}{note && <span className="ml-1.5 text-xs text-mist">{note}</span>}</span>
        <span className="flex shrink-0 items-baseline gap-3 tabular-nums">
          {series.map(s => (
            <span key={s.name} className="flex items-baseline gap-1.5">
              {series.length > 1 && <>
                <span className="h-0.5 w-3 self-center" style={{ background: s.color }} />
                <span className="text-xs text-mist">{s.name}</span>
              </>}
              <span className="font-semibold">
                {at == null && current != null ? current : format(s.values[at ?? last])}
              </span>
            </span>
          ))}
        </span>
      </figcaption>
      {turns.length > 1 && (
        <>
          <div className="relative mt-1.5 h-14 cursor-crosshair border-b border-rim" role="img"
            aria-label={`${title} from turn ${int(first)} to ${int(turns[last])}. Peak ${format(max)}.`}
            onPointerMove={move} onPointerLeave={() => setHover(null)}>
            {shadeFrom != null && shadeFrom > 0 && (
              <div className="absolute inset-y-0 right-0 bg-ledge/70" style={{ left: `${x(shadeFrom - 1)}%` }} />
            )}
            <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="absolute inset-0 h-full w-full overflow-visible">
              {series.map(s => (
                <path key={s.name} d={path(s.values)} fill="none" stroke={s.color} strokeWidth="2"
                  strokeLinejoin="round" strokeLinecap="round" vectorEffect="non-scaling-stroke" />
              ))}
            </svg>
            {at != null && <>
              <div className="absolute inset-y-0 w-px bg-mist/60" style={{ left: `${x(at)}%` }} />
              {series.map(s => s.values[at] != null && (
                <div key={s.name} className="absolute h-2 w-2 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-hull"
                  style={{ background: s.color, left: `${x(at)}%`, top: `${y(s.values[at]!)}%` }} />
              ))}
            </>}
          </div>
          <div className="mt-1 flex justify-between text-xs tabular-nums text-mist">
            <span>{at == null ? `Turn ${int(first)}` : `At turn ${int(turns[at])}`}</span>
            <span>Peak {format(max)}</span>
          </div>
        </>
      )}
    </figure>
  );
}
