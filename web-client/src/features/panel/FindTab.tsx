import { useState } from 'react';
import { FIND_FIELDS, type FindResult } from '../../types';
import { Button } from '../../ui/controls';
import { int, num } from '../../ui/format';
import { worldClient } from '../sim/api/worldClient';

const PAGE = 50;
const examples = [
  ['Can reproduce', 'reproduction_ready == 1'],
  ['Hunters', 'prey >= 5'],
  ['Big brains', 'neurons >= 3'],
  ['Old age', 'age > 1000'],
] as const;
const columns = [['id', 'Organism'], ['generation', 'Generation'], ['age', 'Age'], ['energy', 'Energy']] as const;

export function FindTab({ worldName, onSelect }: { worldName: string | null; onSelect: (id: number) => void }) {
  const [query, setQuery] = useState('');
  const [answer, setAnswer] = useState<{ query: string; result: FindResult } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [searching, setSearching] = useState(false);

  const search = async (text: string, limit = PAGE) => {
    if (!worldName || !text.trim()) return;
    setSearching(true);
    try {
      setAnswer({ query: text, result: await worldClient.find(worldName, text.trim(), limit, columns.map(([key]) => key)) });
      setError(null);
    } catch (err) {
      setAnswer(null);
      setError(err instanceof Error ? err.message : 'The search failed.');
    } finally {
      setSearching(false);
    }
  };

  const result = answer?.result;
  return (
    <div className="space-y-5">
      <form onSubmit={e => { e.preventDefault(); void search(query); }}>
        <label htmlFor="query" className="mb-2 block text-base font-semibold">Find organisms</label>
        <div className="flex gap-2">
          <input id="query" value={query} onChange={e => setQuery(e.target.value)} spellCheck={false} autoComplete="off"
            placeholder="energy > 100 and age < 50"
            className="h-9 min-w-0 flex-1 rounded-md bg-ledge px-3 font-mono text-xs placeholder:text-mist/70" />
          <Button type="submit" kind="primary" className="!h-9" disabled={searching || !query.trim()}>Find</Button>
        </div>
        <div className="mt-2.5 flex flex-wrap gap-1.5">
          {examples.map(([label, text]) => (
            <Button key={label} className="!h-7 !px-2.5 text-xs" onClick={() => { setQuery(text); void search(text); }}>{label}</Button>
          ))}
        </div>
        <details className="mt-3 text-mist">
          <summary className="cursor-pointer list-none underline underline-offset-2 hover:text-foam">What can I search for?</summary>
          <p className="mt-2 font-mono text-xs leading-5">{FIND_FIELDS.join(', ')}</p>
          <p className="mt-2">You can also use any inherited trait, such as <code>max_organism_age</code>.</p>
          <p className="mt-2">Compare a field with a number. Yes or no fields use 1 or 0. Join comparisons with <code>and</code> or <code>or</code>.</p>
        </details>
      </form>

      {error && <p role="alert" className="text-alarm [overflow-wrap:anywhere]">{error}</p>}
      {result && (result.matched === 0 ? <p className="text-mist">No living organism matches.</p> : (
        <div>
          <p className="mb-2 text-mist">
            <span className="font-semibold text-foam">{int(result.matched)}</span> found{result.shown < result.matched && `, first ${int(result.shown)} shown`}
          </p>
          <table className="w-full tabular-nums">
            <thead className="text-xs text-mist">
              <tr>{columns.map(([key, label], i) => <th key={key} className={`pb-1 font-normal ${i ? 'text-right' : 'text-left'}`}>{label}</th>)}</tr>
            </thead>
            <tbody>
              {result.rows.map(row => (
                <tr key={Number(row.id)} onClick={() => onSelect(Number(row.id))} className="cursor-pointer border-t border-rim/50 hover:bg-ledge">
                  {columns.map(([key], i) => (
                    <td key={key} className={`py-1.5 ${i ? 'text-right' : ''}`}>
                      {i ? num(Number(row[key])) : <button type="button" className="underline decoration-rim underline-offset-2">{String(row.id)}</button>}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          {result.shown < result.matched && (
            <Button className="mt-3 w-full" disabled={searching} onClick={() => void search(answer.query, result.shown + PAGE)}>Show more</Button>
          )}
        </div>
      ))}
    </div>
  );
}
