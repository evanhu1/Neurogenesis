import { useEffect, useRef, useState, type PointerEvent } from 'react';
import { Section } from '../../ui/controls';
import { int, percent } from '../../ui/format';
import { lineageColor } from '../../ui/lineageColors';
import type { LineageTrajectory } from '../../types';
import type { LineageSlots } from '../sim/lineages';

const ROWS = 8;

type Band = { id: number | null; from: number[]; to: number[] };

function layoutShares({ turns, population, series }: LineageTrajectory, slots: LineageSlots) {
  const histories = new Map(series.map(({ species_id, counts }) => [species_id, counts]));
  const ids = Object.keys(slots).sort((a, b) => slots[a] - slots[b]).map(Number).filter(id => histories.has(id));
  const bands: Band[] = [...ids, null].map(id => ({ id, from: [], to: [] }));
  turns.forEach((_, i) => {
    let top = 0;
    for (const band of bands) {
      band.from.push(top);
      top = band.id == null ? 1 : top + histories.get(band.id)![i] / (population[i] || 1);
      band.to.push(top);
    }
  });
  return bands;
}

function xAt(turns: readonly number[], i: number, width: number) {
  const span = turns[turns.length - 1] - turns[0];
  return span ? ((turns[i] - turns[0]) / span) * width : i ? width : 0;
}

export function Lineages({ history, counts, slots, onSelect }: {
  history: LineageTrajectory | null;
  counts: Readonly<Record<string, number>>;
  slots: LineageSlots;
  onSelect: (id: number) => void;
}) {
  const [lit, setLit] = useState<number | null>(null);
  const alive = Object.keys(counts);
  let total = 0;
  for (const id of alive) total += counts[id];
  const rows = alive.sort((a, b) => counts[b] - counts[a] || Number(a) - Number(b)).slice(0, ROWS);
  return (
    <Section title="Founder lineages" aside={`${int(alive.length)} alive`}>
      {history && <Shares history={history} slots={slots} lit={lit} setLit={setLit} onSelect={onSelect} />}
      <ul className="-mx-2 mt-3 grid grid-flow-col grid-cols-2 gap-x-2"
        style={{ gridTemplateRows: `repeat(${Math.ceil(rows.length / 2)}, auto)` }} onPointerLeave={() => setLit(null)}>
        {rows.map(id => (
          <li key={id}>
            <button type="button" title={`${int(counts[id])} organisms. Click to follow a member.`}
              onPointerEnter={() => setLit(Number(id))} onClick={() => onSelect(Number(id))}
              className={`flex h-8 w-full items-center gap-2.5 rounded-md px-2 text-left tabular-nums hover:bg-ledge ${lit === Number(id) ? 'bg-ledge' : ''}`}>
              <span className="h-3 w-3 rounded-sm" style={{ background: lineageColor(slots[id]) }} />
              <span>{id}</span>
              <span className="ml-auto text-mist">{int(counts[id])}</span>
              <span className="w-9 text-right font-semibold">{percent(counts[id] / total)}</span>
            </button>
          </li>
        ))}
      </ul>
    </Section>
  );
}

function Shares({ history, slots, lit, setLit, onSelect }: {
  history: LineageTrajectory;
  slots: LineageSlots;
  lit: number | null;
  setLit: (id: number | null) => void;
  onSelect: (id: number) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [pointer, setPointer] = useState<{ x: number; y: number } | null>(null);
  const { turns } = history;
  const bands = layoutShares(history, slots);

  useEffect(() => {
    const canvas = canvasRef.current!;
    const observer = new ResizeObserver(() => setSize({ width: canvas.clientWidth, height: canvas.clientHeight }));
    observer.observe(canvas);
    return () => observer.disconnect();
  }, []);

  const hitAt = ({ x, y }: { x: number; y: number }) => {
    let column = 0;
    turns.forEach((_, i) => {
      if (Math.abs(xAt(turns, i, size.width) - x) < Math.abs(xAt(turns, column, size.width) - x)) column = i;
    });
    const level = 1 - y / size.height;
    const band = bands.find(b => level >= b.from[column] && level <= b.to[column]);
    return band ? { band, column } : null;
  };
  const hit = pointer ? hitAt(pointer) : null;

  useEffect(() => {
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext('2d')!;
    const { width, height } = size;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.scale(dpr, dpr);
    if (!width) return;
    const columns = turns.length > 1 ? turns.map((_, i) => i) : [0, 0];
    const px = (k: number) => turns.length > 1 ? xAt(turns, k, width) : k * width;
    const py = (share: number) => height * (1 - share);
    for (const band of bands) {
      ctx.beginPath();
      columns.forEach((c, k) => ctx.lineTo(px(k), py(band.to[c])));
      for (let k = columns.length - 1; k >= 0; k--) ctx.lineTo(px(k), py(band.from[columns[k]]));
      ctx.closePath();
      ctx.globalAlpha = lit == null || lit === band.id ? 1 : 0.3;
      ctx.fillStyle = lineageColor(band.id == null ? undefined : slots[band.id]);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
    ctx.strokeStyle = '#1c1b1e';
    ctx.lineWidth = 1.5;
    for (const band of bands) {
      ctx.beginPath();
      columns.forEach((c, k) => {
        if (band.to[c] - band.from[c] < 3 / height) ctx.moveTo(px(k), py(band.to[c]));
        else ctx.lineTo(px(k), py(band.to[c]));
      });
      ctx.stroke();
    }
  });

  const move = (e: PointerEvent) => {
    const box = e.currentTarget.getBoundingClientRect();
    const next = { x: e.clientX - box.left, y: e.clientY - box.top };
    setPointer(next);
    setLit(hitAt(next)?.band.id ?? null);
  };
  const share = hit ? hit.band.to[hit.column] - hit.band.from[hit.column] : 0;
  return (
    <figure>
      <canvas ref={canvasRef} role="img" className={`block h-36 w-full rounded-sm ${hit?.band.id != null ? 'cursor-pointer' : ''}`}
        aria-label="Share of the population by founder lineage since recording began. The list below names the largest."
        onPointerMove={move} onPointerLeave={() => { setPointer(null); setLit(null); }}
        onClick={() => { if (hit?.band.id != null) onSelect(hit.band.id); }} />
      <figcaption className="mt-1 flex justify-between gap-3 text-xs tabular-nums text-mist">
        {hit ? <>
          <span className="text-foam">{hit.band.id == null ? 'All others' : `Lineage ${hit.band.id}`}, {percent(share)} of organisms</span>
          <span>Turn {int(turns[hit.column])}</span>
        </> : turns.length > 1 ? <>
          <span>Turn {int(turns[0])}</span>
          <span>{int(turns[turns.length - 1])}</span>
        </> : <span>Share of organisms now. Run the world to see it change.</span>}
      </figcaption>
    </figure>
  );
}
