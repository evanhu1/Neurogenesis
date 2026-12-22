import { useEffect, useState } from 'react';
import { worldClient } from '../sim/api/worldClient';
import type { WorldController } from '../sim/hooks/useWorld';
import { ControlButton } from './ControlButton';

const MAX_SKIP_COUNT = 1_000_000_000;

const PlayIcon = (
  <svg aria-hidden="true" viewBox="0 0 16 16" className="h-3 w-3 fill-current">
    <path d="M4.5 2.7v10.6c0 .6.65.95 1.15.63l8.3-5.3a.75.75 0 0 0 0-1.26l-8.3-5.3a.75.75 0 0 0-1.15.63Z" />
  </svg>
);

const PauseIcon = (
  <svg aria-hidden="true" viewBox="0 0 16 16" className="h-3 w-3 fill-current">
    <path d="M4 2.5h2.6v11H4v-11Zm5.4 0H12v11H9.4v-11Z" />
  </svg>
);

const RUN_BUTTON = {
  idle: { label: 'Run', pending: false },
  running: { label: 'Pause', pending: false },
  pending: { label: 'Preparing…', pending: true },
  pausing: { label: 'Saving…', pending: true },
} satisfies Record<WorldController['activity'], { label: string; pending: boolean }>;

const INPUT_CLASSES =
  'rounded-lg border border-line bg-surface/60 px-2 py-1 font-mono text-[11px] text-ink/85 outline-none transition focus:border-accent/50 disabled:cursor-not-allowed disabled:opacity-40';

function SectionLabel({ children }: { children: string }) {
  return (
    <h3 className="text-[11px] font-semibold uppercase tracking-[0.18em] text-ink/60">
      {children}
    </h3>
  );
}

type SimulationControlsPanelProps = {
  world: WorldController;
};

export function SimulationControlsPanel({ world }: SimulationControlsPanelProps) {
  const { snapshot, isRunning, activity, speedLevelIndex, speedLevels } = world;
  const [skipCountInput, setSkipCountInput] = useState('1000');
  const [seedInput, setSeedInput] = useState('');
  const [seedFromFounders, setSeedFromFounders] = useState(false);
  const [saved, setSaved] = useState<string[]>([]);
  const [listError, setListError] = useState(false);
  const [refresh, setRefresh] = useState(0);

  useEffect(() => {
    let current = true;
    worldClient.listWorlds().then(names => {
      if (!current) return;
      setSaved(names);
      setListError(false);
    }).catch(() => { if (current) setListError(true); });
    return () => { current = false; };
  }, [world.worldName, refresh]);

  const filesBusy = activity !== 'idle';
  const stepDisabled = filesBusy || !snapshot;
  const runButton = RUN_BUTTON[activity];

  useEffect(() => {
    if (!snapshot) return;
    setSeedInput(String(snapshot.rng_seed));
    setSeedFromFounders(false);
  }, [snapshot?.rng_seed, world.worldName]);

  useEffect(() => {
    if (world.founderPool.length === 0) setSeedFromFounders(false);
  }, [world.founderPool.length]);

  const runSkip = () => {
    if (stepDisabled) return;
    const parsed = Number.parseInt(skipCountInput, 10);
    if (!Number.isFinite(parsed)) return;
    const count = Math.max(1, Math.min(parsed, MAX_SKIP_COUNT));
    world.step(count);
    setSkipCountInput(String(count));
  };

  return (
    <section className="mt-3">
      <SectionLabel>Simulation</SectionLabel>

      <div className="mt-1.5 flex gap-1.5">
        <ControlButton
          variant="primary"
          className="h-10 flex-1"
          disabled={runButton.pending || !snapshot}
          icon={isRunning ? PauseIcon : PlayIcon}
          label={runButton.label}
          onClick={world.toggleRun}
        />
      </div>

      <div className="mt-2 flex items-center gap-2">
        <span className="text-[11px] font-medium uppercase tracking-wide text-ink/60">Speed</span>
        <input
          aria-label="Simulation speed"
          type="range"
          min={0}
          max={speedLevels.length - 1}
          step={1}
          value={speedLevelIndex}
          onChange={(evt) => {
            const level = Number.parseInt(evt.target.value, 10);
            if (Number.isFinite(level)) world.setSpeedLevelIndex(level);
          }}
          className="h-1 min-w-0 flex-1 cursor-pointer"
        />
        <span className="w-12 text-right font-mono text-[11px] text-ink/55">
          {speedLevels[speedLevelIndex]} t/s
        </span>
      </div>

      <div className="mt-3 flex items-center gap-1.5">
        <span className="text-[11px] font-medium uppercase tracking-wide text-ink/60">Step</span>
        <ControlButton label="×1" onClick={() => world.step(1)} disabled={stepDisabled} />
        <ControlButton label="×10" onClick={() => world.step(10)} disabled={stepDisabled} />
        <ControlButton label="×100" onClick={() => world.step(100)} disabled={stepDisabled} />
      </div>
      <div className="mt-2 flex items-center gap-1.5">
        <input
          aria-label="Skip step count"
          type="number"
          min={1}
          step={1}
          value={skipCountInput}
          disabled={stepDisabled}
          onChange={(evt) => setSkipCountInput(evt.target.value)}
          onKeyDown={(evt) => {
            if (evt.key === 'Enter') runSkip();
          }}
          className={`min-w-0 flex-1 ${INPUT_CLASSES}`}
        />
        <ControlButton label="Advance turns" onClick={runSkip} disabled={stepDisabled} />
      </div>

      <div className="mt-3">
        <div className="flex items-center justify-between">
          <SectionLabel>Saved worlds</SectionLabel>
          <button type="button" className="text-[11px] font-medium text-accent hover:underline"
            onClick={() => setRefresh(n => n + 1)}>Refresh</button>
        </div>
        <select className={`mt-1.5 w-full truncate ${INPUT_CLASSES}`} aria-label="Open saved world"
          value={world.worldName ?? ''} disabled={filesBusy}
          onChange={event => void world.openWorld(event.target.value)}>
          {!world.worldName && <option value="">Open a world…</option>}
          {world.worldName && !saved.includes(world.worldName) &&
            <option value={world.worldName}>{world.worldName}</option>}
          {saved.map(name => <option key={name} value={name}>{name}</option>)}
        </select>
        {listError && <p className="mt-1 text-xs text-rose-700">Could not list saved worlds.</p>}
      </div>

      <div className="mt-3">
        <SectionLabel>World seed</SectionLabel>
        <div className="mt-1.5 flex items-center gap-1.5">
          <input
            aria-label="World seed"
            disabled={filesBusy}
            type="text"
            inputMode="numeric"
            pattern="[0-9]*"
            value={seedInput}
            onChange={(evt) => setSeedInput(evt.target.value)}
            placeholder="Seed"
            className={`min-w-0 flex-1 ${INPUT_CLASSES}`}
          />
          <ControlButton label="New world" disabled={filesBusy} onClick={() => void world.createWorld(seedInput, seedFromFounders && world.founderPool.length > 0)} />
        </div>
        {world.founderPool.length > 0 && (
          <label className="mt-2 flex items-center gap-2 text-[11px] text-ink/75">
            <input type="checkbox" className="accent-accent" checked={seedFromFounders}
              disabled={filesBusy} onChange={e => setSeedFromFounders(e.target.checked)} />
            Use saved founders
          </label>
        )}
      </div>
    </section>
  );
}
