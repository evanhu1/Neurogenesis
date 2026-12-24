import { useRef, useState } from 'react';
import { ACTIONS, CELLS, SENSES, type Cue, type Link, type OrganismState } from '../../types';
import { CUE_COLORS } from '../../ui/colors';
import { Button, CloseIcon, Section } from '../../ui/controls';
import { words } from '../../ui/format';

type Size = { width: number; height: number; margin: number; numbers?: boolean };
type Side = { names: readonly string[]; values: Record<string, number>; x: number; toward: 1 | -1 };

const UPPER = ACTIONS.length - CELLS.length;

function rowOf(names: readonly string[], name: string) {
  const row = names.indexOf(name) + 0.5, others = names.length - CELLS.length;
  return row < others ? (row * UPPER) / others : row - others + UPPER;
}

function merged(links: Link[]) {
  const pairs = new Map<string, Link>();
  for (const link of links) {
    const pair = link.from + link.to;
    pairs.set(pair, { ...link, weight: link.weight + (pairs.get(pair)?.weight ?? 0) });
  }
  return [...pairs.values()];
}

function Picture({ organism, width, height, margin, numbers }: { organism: OrganismState } & Size) {
  const { id, senses, drives, genome } = organism;
  const level = (names: readonly string[], name: string) => (height * rowOf(names, name)) / ACTIONS.length;
  const side = ({ names, values, x, toward }: Side) => names.map((name) => (
    <g key={name} transform={`translate(${x} ${level(names, name)})`}>
      <circle r="5" className="fill-hull" />
      <circle r="5" strokeWidth="1.5" style={{ color: CUE_COLORS[name as Cue] }}
        className="fill-current stroke-current" fillOpacity={Math.min(1, Math.abs(values[name]))} />
      <text x={12 * toward} y="4.5" textAnchor={toward > 0 ? 'start' : 'end'} className="fill-foam">
        {words(name)}{numbers && ` ${values[name].toFixed(2)}`}
      </text>
    </g>
  ));
  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="h-full w-full text-[13px] tabular-nums text-foam" role="img" aria-label={`Brain of organism ${id}`}>
      {merged(genome.links).map(({ from, to, weight }, i) => {
        const [x, y] = [margin, level(SENSES, from)];
        const [dx, dy] = [width - 2 * margin, level(ACTIONS, to) - y];
        const along = 0.2 + 0.15 * (i % 5);
        return (
          <g key={from + to} className={weight < 0 ? 'text-ember' : 'text-foam'}>
            <line x1={x} y1={y} x2={x + dx} y2={y + dy} stroke="currentColor" strokeWidth={Math.min(5, 1 + Math.abs(weight))}
              opacity={0.15 + 0.85 * Math.min(1, Math.abs(weight * senses[from]))} />
            {numbers && (
              <text x={x + dx * along} y={y + dy * along + 4.5} textAnchor="middle" className="fill-current stroke-hull"
                strokeWidth="4" paintOrder="stroke">{weight.toFixed(1)}</text>
            )}
          </g>
        );
      })}
      {side({ names: SENSES, values: senses, x: margin, toward: -1 })}
      {side({ names: ACTIONS, values: drives, x: width - margin, toward: 1 })}
    </svg>
  );
}

function Key() {
  return (
    <div className="flex gap-4 text-xs text-mist">
      <span className="flex items-center gap-1.5"><span className="h-0.5 w-4 bg-foam" />Raises</span>
      <span className="flex items-center gap-1.5"><span className="h-0.5 w-4 bg-ember" />Lowers</span>
      <span>Brighter while it acts</span>
    </div>
  );
}

export function BrainView({ organism }: { organism: OrganismState }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [expanded, setExpanded] = useState(false);
  const expand = () => {
    dialog.current?.showModal();
    setExpanded(true);
  };
  return (
    <Section title="Brain" aside={<Button className="!h-7 !px-2.5 text-xs" onClick={expand}>Expand</Button>}>
      <div className="mb-2 h-[270px] cursor-zoom-in" onClick={expand}>
        <Picture organism={organism} width={360} height={270} margin={84} />
      </div>
      <Key />
      <dialog ref={dialog} onClose={() => setExpanded(false)} onClick={e => { if (e.target === dialog.current) dialog.current.close(); }}
        className="h-[92vh] w-[min(1280px,94vw)] max-w-none rounded-lg bg-hull p-0 text-foam">
        {expanded && (
          <div className="flex h-full flex-col">
            <header className="flex items-center gap-6 py-3 pl-5 pr-3">
              <h2 className="text-lg font-semibold">Brain of organism {organism.id}</h2>
              <Key />
              <Button kind="bare" className="ml-auto !px-2" aria-label="Close" onClick={() => dialog.current?.close()}><CloseIcon /></Button>
            </header>
            <div className="min-h-0 flex-1 px-5 pb-5"><Picture organism={organism} width={900} height={560} margin={130} numbers /></div>
          </div>
        )}
      </dialog>
    </Section>
  );
}
