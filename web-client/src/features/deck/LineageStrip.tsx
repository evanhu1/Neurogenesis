import { useEffect, useRef, useState, type PointerEvent } from 'react';
import { int, percent } from '../../ui/format';
import type { SpeciesPopulationPoint } from '../sim/history';

const MAX_BANDS = 12;
const MAX_COLUMNS = 360;
const REST = '#2b5160';

type Band = { id: number | null; from: number[]; to: number[] };
type Layout = { points: SpeciesPopulationPoint[]; bands: Band[]; peak: number };

function layoutBands(history: readonly SpeciesPopulationPoint[], selected: number | null): Layout | null {
  const latest = history.at(-1);
  if (!latest) return null;
  const stride = Math.max(1, Math.ceil(history.length / MAX_COLUMNS));
  const points = history.filter((_, i) => (history.length - 1 - i) % stride === 0);
  const middle = points[points.length >> 1].speciesCounts;
  const score = (id: string) => Math.max(latest.speciesCounts[id] ?? 0, middle[id] ?? 0);
  const ranked = [...new Set([...Object.keys(latest.speciesCounts), ...Object.keys(middle)])]
    .sort((a, b) => score(b) - score(a) || Number(a) - Number(b))
    .slice(0, MAX_BANDS).map(Number);
  if (selected != null && !ranked.includes(selected)) ranked.push(selected);
  ranked.sort((a, b) => a - b);
  const bands: Band[] = [...ranked, null].map(id => ({ id, from: [], to: [] }));
  let peak = 1;
  for (const { speciesCounts } of points) {
    let total = 0, top = 0;
    for (const id in speciesCounts) total += speciesCounts[id];
    for (const band of bands) {
      band.from.push(top);
      top = band.id == null ? total : top + (speciesCounts[band.id] ?? 0);
      band.to.push(top);
    }
    peak = Math.max(peak, total);
  }
  return { points, bands, peak };
}

function xAt(points: SpeciesPopulationPoint[], i: number, width: number) {
  const first = points[0].turn, span = points[points.length - 1].turn - first;
  return span ? ((points[i].turn - first) / span) * width : i ? width : 0;
}

export function LineageStrip({ history, colors, selected, onSelect }: {
  history: readonly SpeciesPopulationPoint[];
  colors: Readonly<Record<string, string>>;
  selected: number | null;
  onSelect: (id: number) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [pointer, setPointer] = useState<{ x: number; y: number } | null>(null);
  const layout = layoutBands(history, selected);

  useEffect(() => {
    const canvas = canvasRef.current!;
    const observer = new ResizeObserver(() => setSize({ width: canvas.clientWidth, height: canvas.clientHeight }));
    observer.observe(canvas);
    return () => observer.disconnect();
  }, []);

  let hit: { band: Band; column: number } | null = null;
  if (layout && pointer) {
    const { points, bands, peak } = layout;
    let column = 0;
    points.forEach((_, i) => {
      if (Math.abs(xAt(points, i, size.width) - pointer.x) < Math.abs(xAt(points, column, size.width) - pointer.x)) column = i;
    });
    const level = (1 - pointer.y / size.height) * peak;
    const band = bands.find(b => level >= b.from[column] && level < b.to[column]);
    if (band) hit = { band, column };
  }
  const lit = hit ? hit.band.id : selected;

  useEffect(() => {
    const canvas = canvasRef.current!, ctx = canvas.getContext('2d')!;
    const { width, height } = size;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.scale(dpr, dpr);
    if (!layout || !width) return;
    const { points, bands, peak } = layout;
    const columns = points.length > 1 ? points.map((_, i) => i) : [0, 0];
    const px = (k: number) => points.length > 1 ? xAt(points, k, width) : k * width;
    const py = (v: number) => height - (v / peak) * (height - 1);
    ctx.font = '600 12px "Hanken Grotesk Variable", sans-serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const band of bands) {
      ctx.beginPath();
      columns.forEach((c, k) => ctx.lineTo(px(k), py(band.to[c])));
      for (let k = columns.length - 1; k >= 0; k--) ctx.lineTo(px(k), py(band.from[columns[k]]));
      ctx.closePath();
      ctx.globalAlpha = lit == null || lit === band.id ? 1 : 0.35;
      ctx.fillStyle = band.id == null ? REST : colors[band.id] ?? REST;
      ctx.fill();
      ctx.globalAlpha = 1;
      const end = points.length - 1;
      const thickness = py(band.from[end]) - py(band.to[end]);
      const middle = (py(band.from[end]) + py(band.to[end])) / 2;
      if (thickness >= 4) {
        ctx.strokeStyle = '#0b2430';
        ctx.lineWidth = 1;
        ctx.stroke();
      }
      if (thickness >= 14 && band.id != null) {
        ctx.fillStyle = '#061b26';
        ctx.fillText(String(band.id), width - 7, middle);
      }
    }
  });

  const count = hit ? hit.band.to[hit.column] - hit.band.from[hit.column] : 0;
  const total = hit && layout ? layout.bands.at(-1)!.to[hit.column] : 1;
  const own = selected == null ? null : layout?.bands.find(b => b.id === selected);
  const ownCount = own ? own.to.at(-1)! - own.from.at(-1)! : 0;
  const at = (e: PointerEvent) => {
    const box = e.currentTarget.getBoundingClientRect();
    return { x: e.clientX - box.left, y: e.clientY - box.top };
  };
  return (
    <div className="min-w-0 flex-1">
      <canvas ref={canvasRef} role="img" className={`block h-12 w-full rounded-sm ${hit?.band.id != null ? 'cursor-pointer' : ''}`}
        aria-label="Population by founder lineage over the turns you have watched. The Evolution tab lists the lineages."
        onPointerMove={e => setPointer(at(e))} onPointerLeave={() => setPointer(null)}
        onClick={() => { if (hit?.band.id != null) onSelect(hit.band.id); }} />
      <div className="mt-1 flex h-4 justify-between gap-4 text-xs tabular-nums text-mist">
        {hit && layout ? (
          <>
            <span className="text-foam">
              {hit.band.id == null ? 'All other lineages' : `Lineage ${hit.band.id}`}: {int(count)} organisms, {percent(count / total)}
            </span>
            <span>{hit.band.id == null ? `Turn ${int(layout.points[hit.column].turn)}` : 'Click to follow a member'}</span>
          </>
        ) : (
          <>
            {own
              ? <span className="text-foam">Following lineage {selected}: {int(ownCount)} organisms, {percent(ownCount / layout!.bands.at(-1)!.to.at(-1)!)}</span>
              : <span>Founder lineages</span>}
            {layout && layout.points.length > 1
              ? <span>Turns {int(layout.points[0].turn)} to {int(layout.points.at(-1)!.turn)}</span>
              : <span>Run the world to see them compete</span>}
          </>
        )}
      </div>
    </div>
  );
}
