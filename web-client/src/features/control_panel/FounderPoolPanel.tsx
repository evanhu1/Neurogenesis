import { hasFounder, MAX_FOUNDERS } from '../sim/founders';
import type { FounderEntry, OrganismState } from '../../types';

type FounderPoolPanelProps = {
  entries: FounderEntry[];
  onDeleteEntry: (index: number) => void;
  onClearAll: () => void;
  onSave: () => void;
  disabled: boolean;
  selected: OrganismState | null;
};

export function FounderPoolPanel({
  entries,
  onDeleteEntry,
  onClearAll,
  onSave,
  selected,
  disabled,
}: FounderPoolPanelProps) {
  const saved = !disabled && !!selected && hasFounder(entries, selected.genome);
  const full = entries.length >= MAX_FOUNDERS;
  return (
    <section className="mt-3 border-t border-line pt-3">
      <div className="flex items-center justify-between">
        <h3 className="text-[11px] font-semibold uppercase tracking-[0.18em] text-ink/60">
          Founders
          <span className="ml-1.5 font-mono text-ink/50">{entries.length}/{MAX_FOUNDERS}</span>
        </h3>
        <button type="button" disabled={disabled || !selected || saved || full} onClick={onSave}
          className="ml-auto mr-2 text-[11px] font-semibold text-accent disabled:opacity-40">
          {saved ? 'Saved' : full ? 'Full' : selected ? 'Save #' + selected.id : 'Save selected'}
        </button>
        {entries.length > 0 && (
          <button
            type="button"
            onClick={onClearAll}
            className="font-mono text-[11px] text-rose-700/75 transition hover:text-rose-400"
          >
            Clear
          </button>
        )}
      </div>

      <p className="mt-2 text-[11px] leading-4 text-ink/65">
        {full ? 'Remove a genome to save another.' : 'Pause and select an organism to save its genome in this browser.'}
      </p>
      {entries.length > 0 && (
        <div className="mt-1 max-h-44 space-y-px overflow-auto scrollbar-none">
          {entries.map((entry, index) => (
            <div
              key={`${entry.source_turn}-${entry.generation}-${index}`}
              className="group flex items-center gap-2 rounded px-1.5 py-1 transition hover:bg-surface"
            >
              <span className="font-mono text-[11px] text-accent">#{entry.organism_id}</span>
              <span className="font-mono text-[11px] text-ink/70">g{entry.generation}</span>
              <span className="min-w-0 truncate text-[11px] text-ink/60" title={entry.source_world}>
                {entry.source_world} · t{entry.source_turn}
              </span>
              <button
                type="button"
                onClick={() => onDeleteEntry(index)}
                className="ml-auto text-ink/60 opacity-60 transition hover:text-rose-400 group-hover:opacity-100"
                aria-label={'Remove founder #' + entry.organism_id}
              >
                <svg
                  xmlns="http://www.w3.org/2000/svg"
                  viewBox="0 0 16 16"
                  fill="currentColor"
                  className="h-3 w-3"
                >
                  <path d="M5.28 4.22a.75.75 0 0 0-1.06 1.06L6.94 8l-2.72 2.72a.75.75 0 1 0 1.06 1.06L8 9.06l2.72 2.72a.75.75 0 1 0 1.06-1.06L9.06 8l2.72-2.72a.75.75 0 0 0-1.06-1.06L8 6.94 5.28 4.22Z" />
                </svg>
              </button>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
