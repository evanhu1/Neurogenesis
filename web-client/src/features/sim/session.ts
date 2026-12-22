import { applyTickDelta, findOrganism } from '../../world';
import type {
  FounderEntry,
  OrganismDetail,
  OrganismId,
  SpeciesId,
  WorldResponse,
  WorldSnapshot,
} from '../../types';
import { openStream, RequestError, worldClient, type WorldStream } from './api/worldClient';
import { founderStatus, loadFounders, storeFounders } from './founders';
import { worldLabel } from '../../ui/format';
import { assignLineageSlots, replayLineageSlots, type LineageSlots } from './lineages';
import { loadPersistedWorldName, persistWorldName } from './storage';

const SPEED_LEVELS = [2, 8, 30, 60, 120] as const;
const OVERVIEW_SAMPLE_INTERVAL_MS = 200;
const REPORT_INTERVAL_MS = 2000;

type WorldDisplay = {
  setWorld: (world: WorldSnapshot) => void;
  showTick: (world: WorldSnapshot) => void;
  setFocusedOrganismId: (id: number | null) => void;
  resetCamera: () => void;
};

type Command = 'opening' | 'creating' | 'advancing';

type Activity =
  | { kind: 'idle' }
  | { kind: 'pending'; command: Command }
  | { kind: 'running' | 'pausing'; stream: WorldStream };

type State = {
  activity: Activity;
  worldName: string | null;
  snapshot: WorldSnapshot | null;
  focus: { id: OrganismId; detail: OrganismDetail | null } | null;
  lineageSlots: LineageSlots;
  speedLevelIndex: number;
  founderPool: FounderEntry[];
  revision: number;
  errorText: string | null;
};

function parseSeed(input?: string) {
  const trimmed = input?.trim();
  if (!trimmed) return Math.floor(Date.now() / 1000);
  if (!/^\d+$/.test(trimmed)) throw new Error('Seed must be a non-negative integer');
  const seed = Number.parseInt(trimmed, 10);
  if (!Number.isSafeInteger(seed)) {
    throw new Error(`Seed must be <= ${Number.MAX_SAFE_INTEGER.toLocaleString()}`);
  }
  return seed;
}

export function createWorldSession() {
  let state: State = {
    activity: { kind: 'idle' },
    worldName: null,
    snapshot: null,
    focus: null,
    lineageSlots: {},
    speedLevelIndex: 1,
    founderPool: loadFounders(),
    revision: 0,
    errorText: null,
  };
  let latest: WorldSnapshot | null = null;
  let display: WorldDisplay | null = null;
  let initialized = false;
  let mounted = false;
  let lineageCursor: { id: SpeciesId; index: number } | null = null;
  let timer: ReturnType<typeof setInterval> | undefined;
  let reportTimer: ReturnType<typeof setInterval> | undefined;
  const listeners = new Set<() => void>();
  let current = controller();

  function stream() {
    return 'stream' in state.activity ? state.activity.stream : null;
  }

  function controller() {
    const { activity, focus, ...view } = state;
    return {
      ...view,
      isRunning: 'stream' in activity,
      pending: activity.kind === 'pending' ? activity.command
        : activity.kind === 'pausing' ? 'saving' as const : null,
      speedLevels: SPEED_LEVELS,
      focusedOrganismId: focus?.id ?? null,
      focusedOrganism: focus?.detail?.organism ?? null,
      registerRenderer,
      openWorld,
      createWorld,
      toggleRun,
      setSpeedLevelIndex,
      step,
      focusOrganism,
      focusLineage,
      dismissError,
      defocusOrganism,
      saveFounder,
      deleteFounderEntry,
      clearFounderPool,
    };
  }

  function update(changes: Partial<State>) {
    state = { ...state, ...changes };
    current = controller();
    for (const listener of listeners) listener();
  }

  function report(error: unknown, fallback: string) {
    update({ errorText: error instanceof Error ? error.message : fallback });
  }

  function registerRenderer(next: WorldDisplay | null) {
    display = next;
    if (display && latest) {
      display.setWorld(latest);
      display.setFocusedOrganismId(state.focus?.id ?? null);
    }
  }

  function refreshReports() {
    update({ revision: state.revision + 1 });
  }

  async function seedLineageSlots(name: string) {
    let slots: LineageSlots = {};
    try {
      const { history } = await worldClient.getLineage(name);
      if (history) slots = replayLineageSlots(history);
    } catch (err) {
      console.warn('Could not read the lineage history', err);
    }
    if (!mounted || state.worldName !== name || !latest) return;
    update({ lineageSlots: assignLineageSlots(slots, latest.metrics.species_counts, latest.organisms.length) });
  }

  function sample() {
    if (!latest || latest === state.snapshot) return;
    const lost = state.focus && !findOrganism(latest, state.focus.id);
    if (lost) display?.setFocusedOrganismId(null);
    update({
      snapshot: latest,
      focus: lost ? null : state.focus,
      lineageSlots: assignLineageSlots(state.lineageSlots, latest.metrics.species_counts, latest.organisms.length),
    });
  }

  function commit({ name, snapshot }: WorldResponse, mode: 'adopt' | 'advance') {
    if (!mounted) return;
    const switching = mode === 'adopt';
    if (switching) {
      persistWorldName(name);
      display?.setFocusedOrganismId(null);
      display?.resetCamera();
    }
    latest = snapshot;
    display?.setWorld(snapshot);
    update({
      worldName: name,
      snapshot,
      focus: switching ? null : state.focus,
      lineageSlots: switching ? {}
        : assignLineageSlots(state.lineageSlots, snapshot.metrics.species_counts, snapshot.organisms.length),
      revision: state.revision + 1,
    });
    if (switching) void seedLineageSlots(name);
  }

  function defocusOrganism() {
    display?.setFocusedOrganismId(null);
    stream()?.send({ type: 'Focus', id: null });
    update({ focus: null });
  }

  async function refreshFocus() {
    const { worldName, focus } = state;
    if (!mounted || !worldName || !focus) return;
    const { id } = focus;
    const socket = stream();
    if (socket) {
      socket.send({ type: 'Focus', id });
      return;
    }
    const snapshot = latest;
    const valid = () => mounted && !stream() && state.focus === focus && latest === snapshot;
    try {
      const detail = await worldClient.getOrganism(worldName, id);
      if (valid() && detail.turn === snapshot?.turn) update({ focus: { id, detail } });
    } catch (err) {
      if (!valid()) return;
      if (err instanceof RequestError && err.status === 404) defocusOrganism();
      else report(err, 'Failed to inspect the organism');
    }
  }

  function focusOrganism(id: OrganismId) {
    if (!findOrganism(latest, id)) {
      update({ errorText: `Organism ${id} is no longer alive.` });
      return;
    }
    display?.setFocusedOrganismId(id);
    if (state.focus?.id !== id) update({ focus: { id, detail: null } });
    void refreshFocus();
  }

  function focusLineage(id: SpeciesId) {
    const members = latest?.organisms.filter(organism => organism.species_id === id);
    if (!members?.length) return;
    const index = lineageCursor?.id === id ? (lineageCursor.index + 1) % members.length : 0;
    lineageCursor = { id, index };
    focusOrganism(members[((members.length >> 1) + index) % members.length].id);
  }

  function dismissError() {
    update({ errorText: null });
  }

  function startStream(name: string) {
    let outcome: 'unconfirmed' | 'saved' | 'error' = 'unconfirmed';
    const speed = () => SPEED_LEVELS[state.speedLevelIndex];
    const socket = openStream(name, speed(), {
      onOpen() {
        if (socket !== stream()) return;
        if (state.activity.kind === 'pausing') {
          socket.send({ type: 'Pause' });
          return;
        }
        socket.send({ type: 'Speed', tps: speed() });
        socket.send({ type: 'Focus', id: state.focus?.id ?? null });
      },
      onFrame(frame) {
        if (socket !== stream()) return;
        switch (frame.type) {
          case 'StateSnapshot':
            latest = frame.data;
            display?.setWorld(latest);
            sample();
            break;
          case 'TickDelta':
            if (!latest) throw new Error('Missing simulation snapshot');
            latest = applyTickDelta(latest, frame.data);
            display?.showTick(latest);
            break;
          case 'OrganismDetail':
            if (frame.data.organism.id === state.focus?.id) {
              update({ focus: { id: state.focus.id, detail: frame.data } });
            }
            break;
          case 'Saved':
            outcome = 'saved';
            refreshReports();
            break;
          case 'Error':
            outcome = 'error';
            update({ errorText: frame.data.message });
            break;
        }
      },
      onError(error) {
        if (socket !== stream()) return;
        outcome = 'error';
        report(error, 'Unable to apply the live simulation frame');
      },
      onClose() {
        if (socket !== stream()) return;
        clearInterval(timer);
        clearInterval(reportTimer);
        sample();
        update({
          activity: { kind: 'idle' },
          errorText: outcome === 'unconfirmed'
            ? 'Stream closed before the server confirmed the save. Check the server and reload the world.'
            : state.errorText,
        });
        if (outcome === 'saved') void refreshFocus();
      },
    });
    timer = setInterval(sample, OVERVIEW_SAMPLE_INTERVAL_MS);
    reportTimer = setInterval(refreshReports, REPORT_INTERVAL_MS);
    update({ activity: { kind: 'running', stream: socket }, errorText: null });
  }

  function toggleRun() {
    if (!mounted) return;
    const { activity, worldName } = state;
    if (activity.kind === 'running') {
      update({ activity: { kind: 'pausing', stream: activity.stream } });
      activity.stream.send({ type: 'Pause' });
    } else if (worldName && activity.kind === 'idle') {
      try {
        startStream(worldName);
      } catch (err) {
        report(err, 'Failed to start the live simulation');
      }
    }
  }

  function setSpeedLevelIndex(index: number) {
    const next = Math.max(0, Math.min(SPEED_LEVELS.length - 1, index));
    update({ speedLevelIndex: next });
    stream()?.send({ type: 'Speed', tps: SPEED_LEVELS[next] });
  }

  async function runFileCommand(command: Command, fallback: string, run: () => Promise<void>) {
    if (!mounted || state.activity.kind !== 'idle') return;
    update({ activity: { kind: 'pending', command } });
    try {
      await run();
    } catch (err) {
      report(err, fallback);
    } finally {
      update({ activity: { kind: 'idle' } });
    }
  }

  async function openWorld(name: string) {
    if (!name) return;
    await runFileCommand('opening', 'Failed to open world', async () => {
      update({ errorText: null });
      let snapshot: WorldSnapshot;
      try {
        snapshot = await worldClient.getSnapshot(name);
      } catch (err) {
        if (!(err instanceof RequestError)) throw err;
        const { title, tag } = worldLabel(name);
        throw new Error(`Could not open ${title}${tag && ` ${tag}`}. An older build may have saved it. Details: ${err.message}`);
      }
      commit({ name, snapshot }, 'adopt');
    });
  }

  function requestWorld(seedInput?: string, seedFromFounders = false) {
    return worldClient.createWorld({
      seed: parseSeed(seedInput),
      report_every: 100,
      founder_genomes: seedFromFounders ? state.founderPool.map(entry => entry.genome) : undefined,
    });
  }

  function createWorld(seedInput?: string, seedFromFounders = false) {
    return runFileCommand('creating', 'Failed to create world', async () => {
      update({ errorText: null });
      commit(await requestWorld(seedInput, seedFromFounders), 'adopt');
    });
  }

  function step(count: number) {
    const { worldName } = state;
    if (!worldName || !Number.isFinite(count)) return;
    void runFileCommand('advancing', 'Failed to step world', async () => {
      commit(await worldClient.step(worldName, Math.max(1, Math.floor(count))), 'advance');
      await refreshFocus();
    });
  }

  function updateFounders(entries: FounderEntry[]) {
    try {
      storeFounders(entries);
      update({ founderPool: entries, errorText: null });
    } catch (err) {
      report(err, 'Could not save founders in this browser');
    }
  }

  function saveFounder() {
    const { worldName, focus, founderPool, activity } = state;
    const selected = focus?.detail?.organism;
    if (!latest || !worldName || !selected || !findOrganism(latest, selected.id) ||
        !founderStatus(founderPool, selected, activity.kind !== 'idle').canSave) return;
    updateFounders([...founderPool, {
      genome: selected.genome,
      organism_id: selected.id,
      generation: selected.generation,
      source_turn: latest.turn,
      source_world: worldName,
    }]);
  }

  function deleteFounderEntry(index: number) {
    updateFounders(state.founderPool.filter((_, i) => i !== index));
  }

  function clearFounderPool() {
    updateFounders([]);
  }

  async function restore() {
    const name = loadPersistedWorldName();
    if (name) {
      try {
        const snapshot = await worldClient.getSnapshot(name);
        commit({ name, snapshot }, 'adopt');
        return;
      } catch (err) {
        if (!mounted) return;
        if (!(err instanceof RequestError)) throw err;
        persistWorldName(null);
      }
    }
    update({ activity: { kind: 'pending', command: 'creating' } });
    commit(await requestWorld(), 'adopt');
  }

  function start() {
    mounted = true;
    if (!initialized) {
      initialized = true;
      void runFileCommand('opening', 'Failed to open world', restore);
    }
    return () => {
      mounted = false;
      clearInterval(timer);
      clearInterval(reportTimer);
      const socket = stream();
      if (socket) {
        update({ activity: { kind: 'idle' } });
        socket.close();
      }
    };
  }

  return {
    start,
    getSnapshot: () => current,
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
}
