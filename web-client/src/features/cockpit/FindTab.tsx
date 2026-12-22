import { useState } from 'react';
import { formatFloat, SectionLabel } from '../../presentation';
import type { OrganismId } from '../../types';
import { worldClient } from '../sim/api/worldClient';
import { useRead } from '../sim/hooks/useRead';

type Search = { name: string; expression: string; limit: number };

function findOrganisms({ name, expression, limit }: Search) {
  return worldClient.find(name, expression, limit, ['id', 'x', 'y', 'z', 'energy', 'age', 'generation']);
}

export function FindTab({
  worldName,
  onFocusOrganism,
}: { worldName: string | null; onFocusOrganism: (id: OrganismId) => void }) {
  const [expr, setExpr] = useState('reproduction_ready == 1');
  const [limit, setLimit] = useState(20);
  const [query, setQuery] = useState<Search | null>(null);
  const { data: result, loading, error } = useRead(query, findOrganisms, {
    retain: true,
    fallback: 'find failed',
  });

  const run = () => {
    const expression = expr.trim();
    if (worldName && expression) setQuery({ name: worldName, expression, limit });
  };

  const columns = result && result.rows.length > 0 ? Object.keys(result.rows[0]) : [];

  return (
    <div className="space-y-3 p-3.5">
      <div className="space-y-1.5">
        <SectionLabel>Predicate</SectionLabel>
        <textarea
          value={expr}
          onChange={(ev) => setExpr(ev.target.value)}
          onKeyDown={(ev) => {
            if (ev.key === 'Enter' && (ev.metaKey || ev.ctrlKey)) run();
          }}
          rows={2}
          placeholder="energy > 100 and age < 50"
          className="w-full resize-none rounded-lg border border-line bg-surface/40 px-2.5 py-1.5 font-mono text-[11px] text-ink/80 outline-none focus:border-accent/40"
        />
        <div className="flex items-center gap-2">
          <label className="flex items-center gap-1.5 text-[11px] text-ink/65">
            limit
            <input
              type="number"
              min={1}
              value={limit}
              onChange={(ev) => setLimit(Math.max(1, Number(ev.target.value) || 1))}
              className="w-16 rounded-md border border-line bg-surface/40 px-1.5 py-0.5 font-mono text-[11px] text-ink/70 outline-none"
            />
          </label>
          <button
            onClick={run}
            disabled={loading}
            className="rounded-md bg-accent px-3 py-1 text-[11px] font-semibold text-white transition hover:bg-accent/90 disabled:opacity-50"
          >
            {loading ? 'Running…' : 'Run'}
          </button>
        </div>
        <p className="text-[11px] leading-4 text-ink/55">
          Use id, x, y, z, energy, health, age, generation, species, consumptions, plant, prey, reproductions,
          neurons, synapses, vision, hue, hebb_eta, body_mass, reproduction_ready or recurrent_inputs (0 or 1). Join comparisons with and/or.
        </p>
      </div>

      {error && <p className="text-[11px] text-clay">{error}</p>}

      {result && (
        <div className="space-y-1.5">
          <SectionLabel>
            {result.matched} match{result.matched === 1 ? '' : 'es'}
            {result.matched > result.shown ? ` · showing ${result.shown}` : ''}
          </SectionLabel>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-[11px]">
              <thead>
                <tr className="text-ink/60">
                  {columns.map((c) => (
                    <th key={c} className="px-1 py-0.5 font-medium">
                      {c}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="font-mono text-ink/70">
                {result.rows.map((row, i) => (
                  <tr
                    key={i}
                    onClick={() => typeof row.id === 'number' && onFocusOrganism(row.id)}
                    className="cursor-pointer border-t border-line/60 transition hover:bg-surface/50"
                  >
                    {columns.map((c) => (
                      <td key={c} className="px-1 py-0.5">
                        {typeof row[c] === 'boolean' ? (row[c] ? 'yes' : 'no') : Number.isInteger(row[c]) ? row[c] : formatFloat(row[c], 2)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
