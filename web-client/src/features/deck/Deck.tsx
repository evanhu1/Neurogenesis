import { useState } from 'react';
import { Button, inputClass } from '../../ui/controls';
import { int } from '../../ui/format';
import type { WorldController } from '../sim/hooks/useWorld';
import { LineageStrip } from './LineageStrip';

const MAX_SKIP = 1_000_000_000;

function RunIcon({ running }: { running: boolean }) {
  return (
    <svg aria-hidden viewBox="0 0 16 16" className="h-3.5 w-3.5 fill-current">
      {running
        ? <path d="M3.5 2h3v12h-3zM9.5 2h3v12h-3z" />
        : <path d="M4 2.2v11.6c0 .6.65.95 1.15.63l9-5.8a.75.75 0 0 0 0-1.26l-9-5.8A.75.75 0 0 0 4 2.2Z" />}
    </svg>
  );
}

export function Deck({ world }: { world: WorldController }) {
  const { isRunning, pending, snapshot } = world;
  const [skip, setSkip] = useState('1000');
  const idle = !!snapshot && !isRunning && !pending;
  return (
    <footer className="col-span-2 flex items-center gap-7 border-t border-rim/50 px-4 py-3">
      <Button kind="primary" className="!h-12 w-28 !rounded-lg text-base" title="Run or pause (Space)"
        disabled={!snapshot || pending != null} onClick={world.toggleRun}>
        <RunIcon running={isRunning} />
        {pending === 'saving' ? 'Saving' : isRunning ? 'Pause' : 'Run'}
      </Button>
      <div className="w-32 shrink-0">
        <div className="text-lg font-semibold tabular-nums">Turn {int(snapshot?.turn)}</div>
        <div className="tabular-nums text-mist">{int(snapshot?.organisms.length)} organisms</div>
      </div>
      <LineageStrip key={world.worldName} history={world.speciesPopulationHistory} colors={world.lineageColors}
        selected={world.focusedOrganism?.species_id ?? null} onSelect={world.focusLineage} />
      <div className="flex shrink-0 items-end gap-6">
        <fieldset>
          <legend className="mb-1 text-xs text-mist">Turns per second</legend>
          <div className="flex rounded-md bg-ledge">
            {world.speedLevels.map((speed, level) => (
              <button key={speed} type="button" aria-pressed={level === world.speedLevelIndex}
                aria-label={`${speed} turns per second`} onClick={() => world.setSpeedLevelIndex(level)}
                className="h-8 min-w-9 rounded-md px-2 tabular-nums text-mist transition-colors hover:text-foam aria-pressed:bg-rim aria-pressed:font-semibold aria-pressed:text-foam">
                {speed}
              </button>
            ))}
          </div>
        </fieldset>
        <form onSubmit={e => {
          e.preventDefault();
          const count = Math.max(1, Math.min(Number.parseInt(skip, 10) || 1, MAX_SKIP));
          setSkip(String(count));
          world.step(count);
        }}>
          <label htmlFor="skip" className="mb-1 block text-xs text-mist">Advance without watching</label>
          <div className="flex gap-1.5">
            <input id="skip" type="number" min={1} max={MAX_SKIP} step={1} required value={skip} disabled={!idle}
              onChange={e => setSkip(e.target.value)} className={`${inputClass} w-20 tabular-nums`} />
            <Button type="submit" className="w-24" disabled={!idle}>{pending === 'advancing' ? 'Working…' : 'Advance'}</Button>
            <Button disabled={!idle} title="Advance one turn (Right arrow)" onClick={() => world.step(1)}>+1</Button>
          </div>
        </form>
      </div>
    </footer>
  );
}
