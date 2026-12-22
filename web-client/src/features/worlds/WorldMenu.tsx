import { useEffect, useState } from 'react';
import { Button, Chevron, CloseIcon, inputClass, Popover } from '../../ui/controls';
import { int, worldLabel } from '../../ui/format';
import { worldClient } from '../sim/api/worldClient';
import type { WorldController } from '../sim/hooks/useWorld';

export function WorldMenu({ world }: { world: WorldController }) {
  const label = world.worldName ? worldLabel(world.worldName) : null;
  return (
    <Popover label="Worlds" className="w-80" trigger={<>
      <span className="font-semibold">{label ? label.title : 'Worlds'}</span>
      {label?.tag && <span className="text-mist">{label.tag}</span>}
      <Chevron />
    </>}>
      {close => <Sheet world={world} close={close} />}
    </Popover>
  );
}

function Sheet({ world, close }: { world: WorldController; close: () => void }) {
  const [names, setNames] = useState<string[] | null>(null);
  const [failed, setFailed] = useState(false);
  const [filter, setFilter] = useState('');
  useEffect(() => {
    let current = true;
    worldClient.listWorlds().then(
      list => { if (current) setNames(list); },
      () => { if (current) setFailed(true); },
    );
    return () => { current = false; };
  }, []);
  const busy = world.isRunning || world.pending != null;
  const shown = names?.filter(name => name.toLowerCase().includes(filter.trim().toLowerCase()));
  return (
    <>
      <NewWorld world={world} busy={busy} close={close} />
      <div className="border-t border-rim/60 p-4">
        <div className="flex items-center justify-between gap-3">
          <h3 className="font-semibold">Saved worlds</h3>
          {names && names.length > 6 && (
            <input className={`${inputClass} w-32`} placeholder="Filter" aria-label="Filter saved worlds"
              value={filter} onChange={e => setFilter(e.target.value)} />
          )}
        </div>
        {busy && <p className="mt-1 text-xs text-mist">Pause to open a different world.</p>}
        {failed && <p className="mt-2 text-alarm">The server did not answer. Start sim-server, then open this menu again.</p>}
        {shown?.length === 0 && <p className="mt-2 text-mist">{filter ? 'No name matches.' : 'No saved worlds yet.'}</p>}
        <ul className="-mx-2 mt-2 max-h-64 overflow-auto">
          {shown?.map(name => {
            const { title, tag } = worldLabel(name);
            const open = name === world.worldName;
            return (
              <li key={name}>
                <button type="button" title={name} disabled={busy || open} aria-current={open}
                  onClick={() => { close(); void world.openWorld(name); }}
                  className="flex h-8 w-full items-center gap-2 rounded-md px-2 text-left enabled:hover:bg-ledge disabled:opacity-50 aria-[current=true]:text-lamp aria-[current=true]:opacity-100">
                  <span className="truncate">{title}</span>
                  {tag && <span className="text-mist">{tag}</span>}
                  {open && <span className="ml-auto text-xs">Open</span>}
                </button>
              </li>
            );
          })}
        </ul>
      </div>
    </>
  );
}

function NewWorld({ world, busy, close }: { world: WorldController; busy: boolean; close: () => void }) {
  const genomes = world.founderPool;
  const [seed, setSeed] = useState('');
  const [useGenomes, setUseGenomes] = useState(false);
  const fromGenomes = useGenomes && genomes.length > 0;
  return (
    <form className="p-4" onSubmit={e => {
      e.preventDefault();
      close();
      void world.createWorld(seed, fromGenomes);
    }}>
      <h3 className="font-semibold">New world</h3>
      <div className="mt-2 flex gap-2">
        <input className={`${inputClass} flex-1`} inputMode="numeric" pattern="[0-9]*" value={seed} disabled={busy}
          placeholder={world.snapshot ? `Random seed (now ${world.snapshot.rng_seed})` : 'Random seed'}
          aria-label="Seed" title="Digits only. The same seed gives the same world."
          onChange={e => setSeed(e.target.value)} />
        <Button type="submit" kind="primary" disabled={busy}>Create</Button>
      </div>
      {genomes.length > 0 && (
        <>
          <label className="mt-3 flex items-center gap-2">
            <input type="checkbox" className="accent-lamp" checked={fromGenomes} disabled={busy}
              onChange={e => setUseGenomes(e.target.checked)} />
            Start from saved genomes
          </label>
          <ul className="mt-1.5 max-h-32 overflow-auto">
            {genomes.map((entry, index) => (
              <li key={`${entry.source_world}/${entry.source_turn}/${entry.organism_id}`} className="flex items-center gap-2">
                <span className="min-w-0 truncate text-mist" title={entry.source_world}>
                  <span className="text-foam">Organism {entry.organism_id}</span>, {worldLabel(entry.source_world).title}, turn {int(entry.source_turn)}
                </span>
                <Button kind="bare" className="ml-auto !h-6 !px-1.5" aria-label={`Remove genome ${entry.organism_id}`}
                  onClick={() => world.deleteFounderEntry(index)}><CloseIcon /></Button>
              </li>
            ))}
          </ul>
          {genomes.length > 1 && (
            <button type="button" className="mt-1 text-xs text-mist underline underline-offset-2 hover:text-foam"
              onClick={world.clearFounderPool}>Remove all {genomes.length}</button>
          )}
        </>
      )}
    </form>
  );
}
