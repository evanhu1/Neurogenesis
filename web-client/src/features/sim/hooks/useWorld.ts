import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { applyTickDelta } from '../../../rendering/delta';
import type { WorldRenderer } from '../../../rendering/WorldRenderer';
import type {
  FounderEntry,
  LiveMetricsData,
  OrganismState,
  WorldOrganismState,
  WorldSnapshot,
} from '../../../types';
import { openStream, sendControl, worldClient } from '../api/worldClient';
import { SPEED_LEVELS } from '../constants';
import { clearPersistedWorldName, loadPersistedWorldName, persistWorldName } from '../storage';
import { hasFounder, loadFounders, MAX_FOUNDERS, storeFounders } from '../founders';
import { captureError } from './captureError';

const DEFAULT_SPEED_LEVEL_INDEX = 1;
const MAX_SPECIES_HISTORY_POINTS = 2048;
const OVERVIEW_SAMPLE_INTERVAL_MS = 200;

export type SpeciesPopulationPoint = {
  turn: number;
  speciesCounts: Record<string, number>;
};

function speciesCountsEqual(a: Record<string, number>, b: Record<string, number>): boolean {
  const keysA = Object.keys(a);
  if (keysA.length !== Object.keys(b).length) return false;
  return keysA.every((key) => a[key] === b[key]);
}

function upsertSpeciesPopulationHistory(
  previous: SpeciesPopulationPoint[],
  point: SpeciesPopulationPoint,
): SpeciesPopulationPoint[] {
  const latest = previous[previous.length - 1];
  if (!latest || point.turn < latest.turn) return [point];
  if (point.turn === latest.turn) {
    if (speciesCountsEqual(latest.speciesCounts, point.speciesCounts)) return previous;
    const next = previous.slice();
    next[next.length - 1] = point;
    return next;
  }
  const trimmed =
    previous.length >= MAX_SPECIES_HISTORY_POINTS
      ? previous.slice(previous.length - MAX_SPECIES_HISTORY_POINTS + 1)
      : previous;
  return trimmed.concat(point);
}

function parseSeedInput(seedInput?: string): { seed: number | null; error: string | null } {
  const trimmed = seedInput?.trim();
  if (!trimmed) return { seed: null, error: null };
  if (!/^\d+$/.test(trimmed)) return { seed: null, error: 'Seed must be a non-negative integer' };
  const parsed = Number.parseInt(trimmed, 10);
  if (!Number.isSafeInteger(parsed)) {
    return { seed: null, error: `Seed must be <= ${Number.MAX_SAFE_INTEGER.toLocaleString()}` };
  }
  return { seed: parsed, error: null };
}

export type WorldController = {
  worldName: string | null;
  snapshot: WorldSnapshot | null;
  liveMetrics: LiveMetricsData | null;
  founderPool: FounderEntry[];
  speciesPopulationHistory: SpeciesPopulationPoint[];
  focusedOrganismId: number | null;
  focusedOrganism: OrganismState | null;
  activeActionNeuronId: number | null;
  isRunning: boolean;
  isStepPending: boolean;
  speedLevels: readonly number[];
  speedLevelIndex: number;
  /** The turn of the world's last persisted state (create / step / pause). */
  savedTurn: number | null;
  /** Bumps whenever the world file is saved, so cockpit reads know to refetch. */
  revision: number;
  errorText: string | null;
  registerRenderer: (renderer: WorldRenderer | null) => void;
  openWorld: (name: string) => Promise<void>;
  createWorld: (seedInput?: string, seedFromFounders?: boolean) => Promise<void>;
  saveFounder: () => void;
  toggleRun: () => void;
  setSpeedLevelIndex: (levelIndex: number) => void;
  step: (count: number) => void;
  focusOrganism: (organism: WorldOrganismState) => void;
  focusOrganismById: (id: number) => void;
  defocusOrganism: () => void;
  deleteFounderEntry: (index: number) => void;
  clearFounderPool: () => void;
};

export function useWorld(): WorldController {
  const [snapshot, setSnapshot] = useState<WorldSnapshot | null>(null);
  const [liveMetrics, setLiveMetrics] = useState<LiveMetricsData | null>(null);
  const [founderPool, setFounderPool] = useState<FounderEntry[]>(loadFounders);
  const [speciesPopulationHistory, setSpeciesPopulationHistory] = useState<SpeciesPopulationPoint[]>(
    [],
  );
  const [focusedOrganismId, setFocusedOrganismId] = useState<number | null>(null);
  const [focusedOrganism, setFocusedOrganism] = useState<OrganismState | null>(null);
  const [activeActionNeuronId, setActiveActionNeuronId] = useState<number | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [isStepPending, setIsStepPending] = useState(false);
  const [speedLevelIndex, setSpeedLevelIndexState] = useState(DEFAULT_SPEED_LEVEL_INDEX);
  const [errorText, setErrorText] = useState<string | null>(null);
  const [worldName, setWorldName] = useState<string | null>(null);
  const [savedTurn, setSavedTurn] = useState<number | null>(null);
  const [revision, setRevision] = useState(0);

  const rendererRef = useRef<WorldRenderer | null>(null);
  const latestSnapshotRef = useRef<WorldSnapshot | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const pausePending = useRef(false);
  const worldNameRef = useRef<string | null>(null);
  const isRunningRef = useRef(false);
  const speedIndexRef = useRef(DEFAULT_SPEED_LEVEL_INDEX);
  const focusedOrganismIdRef = useRef<number | null>(null);
  const initStartedRef = useRef(false);

  const setError = useCallback((err: unknown, fallback: string) => {
    captureError(setErrorText, err, fallback);
  }, []);

  const recordSpeciesHistory = useCallback((snap: WorldSnapshot) => {
    setSpeciesPopulationHistory((previous) =>
      upsertSpeciesPopulationHistory(previous, {
        turn: snap.turn,
        speciesCounts: { ...snap.metrics.species_counts },
      }),
    );
  }, []);

  const pushOverviewFrom = useCallback(
    (snap: WorldSnapshot) => {
      setSnapshot(snap);
      setLiveMetrics({ turn: snap.turn, metrics: snap.metrics });
      recordSpeciesHistory(snap);
    },
    [recordSpeciesHistory],
  );

  // Mark the world file as persisted at `turn` so the cockpit reads refetch.
  // Fires only on saves (create / step / pause), never per stream tick.
  const markSaved = useCallback((turn: number) => {
    setSavedTurn(turn);
    setRevision((r) => r + 1);
  }, []);

  // Apply a full snapshot to the renderer + React overview state (static feed:
  // load / create / step / run-to). These all correspond to a server-side save.
  const commitSnapshot = useCallback(
    (snap: WorldSnapshot) => {
      latestSnapshotRef.current = snap;
      rendererRef.current?.setWorld(snap);
      pushOverviewFrom(snap);
      markSaved(snap.turn);
    },
    [markSaved, pushOverviewFrom],
  );

  // Read the renderer's in-memory snapshot into React overview state (during a
  // live run the renderer, not React, holds the per-tick world).
  const syncFromRenderer = useCallback(() => {
    const snap = latestSnapshotRef.current;
    if (!snap) return;
    latestSnapshotRef.current = snap;
    pushOverviewFrom(snap);
    // Defocus if the focused organism has died out of the world.
    const focusId = focusedOrganismIdRef.current;
    if (focusId != null && !snap.organisms.some((o) => o.id === focusId)) {
      focusedOrganismIdRef.current = null;
      rendererRef.current?.setFocusedOrganismId(null);
      setFocusedOrganismId(null);
      setFocusedOrganism(null);
      setActiveActionNeuronId(null);
    }
  }, [pushOverviewFrom]);

  const defocusOrganism = useCallback(() => {
    focusedOrganismIdRef.current = null;
    rendererRef.current?.setFocusedOrganismId(null);
    setFocusedOrganismId(null);
    setFocusedOrganism(null);
    setActiveActionNeuronId(null);
    sendControl(wsRef.current, { type: 'Focus', id: null });
  }, []);

  // Inspect the live resident world while streaming. A late HTTP response
  // must not overwrite a newer selection, step or live frame.
  const refreshFocusedDetail = useCallback(async () => {
    const name = worldNameRef.current;
    const id = focusedOrganismIdRef.current;
    if (!name || id == null) return;
    if (isRunningRef.current) {
      sendControl(wsRef.current, { type: 'Focus', id });
      return;
    }
    const turn = latestSnapshotRef.current?.turn;
    const current = () => !isRunningRef.current && worldNameRef.current === name &&
      focusedOrganismIdRef.current === id && latestSnapshotRef.current?.turn === turn;
    try {
      const detail = await worldClient.getOrganism(name, id);
      if (!current() || detail.turn !== turn) return;
      setFocusedOrganism(detail.organism);
      setActiveActionNeuronId(detail.active_action_neuron_id);
    } catch (err) {
      if (!current()) return;
      if ((err as { status?: number }).status === 404) defocusOrganism();
      else setError(err, 'Failed to inspect the organism');
    }
  }, [defocusOrganism, setError]);

  const registerRenderer = useCallback((renderer: WorldRenderer | null) => {
    rendererRef.current = renderer;
    if (renderer && latestSnapshotRef.current) {
      renderer.setWorld(latestSnapshotRef.current);
      renderer.setFocusedOrganismId(focusedOrganismIdRef.current);
    }
  }, []);

  // --- Streaming ------------------------------------------------------------

  const startStream = useCallback(
    (name: string, tps: number) => {
      setErrorText(null);
      let acknowledged = false;
      let errored = false;
      const socket = openStream(name, tps, {
        onOpen: () => {
          if (wsRef.current !== socket) return;
          if (pausePending.current) {
            sendControl(socket, { type: 'Pause' });
            return;
          }
          sendControl(socket, { type: 'Speed', tps: SPEED_LEVELS[speedIndexRef.current] });
          sendControl(socket, { type: 'Focus', id: focusedOrganismIdRef.current });
        },
        onFrame: (frame) => {
          if (wsRef.current !== socket) return;
          const renderer = rendererRef.current;
          switch (frame.type) {
            case 'StateSnapshot':
              latestSnapshotRef.current = frame.data;
              renderer?.setWorld(frame.data);
              syncFromRenderer();
              break;
            case 'TickDelta':
              if (renderer) {
                renderer.applyDelta(frame.data);
                latestSnapshotRef.current = renderer.getSnapshot();
              } else if (latestSnapshotRef.current) {
                latestSnapshotRef.current = applyTickDelta(latestSnapshotRef.current, frame.data);
              }
              break;
            case 'OrganismDetail':
              if (frame.data.organism.id === focusedOrganismIdRef.current) {
                setFocusedOrganism(frame.data.organism);
                setActiveActionNeuronId(frame.data.active_action_neuron_id);
              }
              break;
            case 'Saved':
              acknowledged = true;
              markSaved(frame.data.turn);
              break;
            case 'Error':
              errored = true;
              setErrorText(frame.data.message);
              break;
          }
        },
        onError: (error) => {
          if (wsRef.current !== socket) return;
          errored = true;
          setError(error, 'Unable to apply the live simulation frame');
        },
        onClose: () => {
          if (wsRef.current !== socket) return;
          wsRef.current = null;
          isRunningRef.current = false;
          pausePending.current = false;
          setIsStepPending(false);
          setIsRunning(false);
          syncFromRenderer();
          if (acknowledged) void refreshFocusedDetail();
          else if (!errored) setErrorText('Stream closed before the server confirmed the save. Check the server and reload the world.');
        },
      });
      wsRef.current = socket;
      isRunningRef.current = true;
      setIsRunning(true);
    },
    [markSaved, refreshFocusedDetail, setError, syncFromRenderer],
  );

  const toggleRun = useCallback(() => {
    const name = worldNameRef.current;
    if (!name || isStepPending || pausePending.current) return;
    if (isRunningRef.current) {
      pausePending.current = true;
      setIsStepPending(true);
      sendControl(wsRef.current, { type: 'Pause' });
    } else {
      startStream(name, SPEED_LEVELS[speedIndexRef.current]);
    }
  }, [isStepPending, startStream]);

  const setSpeedLevelIndex = useCallback((levelIndex: number) => {
    const next = Math.max(0, Math.min(SPEED_LEVELS.length - 1, levelIndex));
    speedIndexRef.current = next;
    setSpeedLevelIndexState(next);
    sendControl(wsRef.current, { type: 'Speed', tps: SPEED_LEVELS[next] });
  }, []);

  // --- World lifecycle ------------------------------------------------------

  const adoptWorld = useCallback(
    (name: string, snap: WorldSnapshot) => {
      worldNameRef.current = name;
      setWorldName(name);
      persistWorldName(name);
      defocusOrganism();
      rendererRef.current?.resetCamera();
      setSpeciesPopulationHistory([]);
      commitSnapshot(snap);
    },
    [commitSnapshot, defocusOrganism],
  );

  const openWorld = useCallback(async (name: string) => {
    if (!name || isRunningRef.current || isStepPending) return;
    setIsStepPending(true);
    try {
      setErrorText(null);
      const next = await worldClient.getSnapshot(name);
      adoptWorld(name, next);
    } catch (err) {
      setError(err, 'Failed to open world');
    } finally {
      setIsStepPending(false);
    }
  }, [adoptWorld, isStepPending, setError]);

  const createWorld = useCallback(
    async (seedInput?: string, seedFromFounders = false) => {
      const { seed, error } = parseSeedInput(seedInput);
      if (error) {
        setErrorText(error);
        return;
      }
      if (isRunningRef.current || isStepPending) return;
      setIsStepPending(true);
      try {
        setErrorText(null);
        const resp = await worldClient.createWorld({
          seed: seed ?? Math.floor(Date.now() / 1000),
          report_every: 100,
          founder_genomes: seedFromFounders ? founderPool.map(entry => entry.genome) : undefined,
        });
        adoptWorld(resp.name, resp.snapshot);
      } catch (err) {
        setError(err, 'Failed to create world');
      } finally {
        setIsStepPending(false);
      }
    },
    [adoptWorld, isStepPending, founderPool, setError],
  );

  const step = useCallback(
    (count: number) => {
      const name = worldNameRef.current;
      const requested = Math.floor(count);
      if (!name || isRunningRef.current || isStepPending || !Number.isFinite(requested)) return;
      setIsStepPending(true);
      void (async () => {
        try {
          const resp = await worldClient.step(name, Math.max(1, requested));
          commitSnapshot(resp.snapshot);
          await refreshFocusedDetail();
        } catch (err) {
          setError(err, 'Failed to step world');
        } finally {
          setIsStepPending(false);
        }
      })();
    },
    [commitSnapshot, isStepPending, refreshFocusedDetail, setError],
  );

  // --- Focus ----------------------------------------------------------------

  const focusOrganismById = useCallback(
    (id: number) => {
      if (!latestSnapshotRef.current?.organisms.some((o) => o.id === id)) {
        setErrorText(`Organism #${id} is no longer alive.`);
        return;
      }
      if (id !== focusedOrganismIdRef.current) {
        setFocusedOrganism(null);
        setActiveActionNeuronId(null);
      }
      focusedOrganismIdRef.current = id;
      setFocusedOrganismId(id);
      rendererRef.current?.setFocusedOrganismId(id);
      void refreshFocusedDetail();
    },
    [refreshFocusedDetail],
  );

  const focusOrganism = useCallback(
    (organism: WorldOrganismState) => focusOrganismById(organism.id),
    [focusOrganismById],
  );

  // --- Founders ------------------------------------------------------------

  const updateFounders = useCallback((entries: FounderEntry[]) => {
    try {
      storeFounders(entries);
      setFounderPool(entries);
      setErrorText(null);
    } catch (err) {
      setError(err, 'Could not save founders in this browser');
    }
  }, [setError]);

  const saveFounder = useCallback(() => {
    const current = latestSnapshotRef.current;
    const name = worldNameRef.current;
    const selected = focusedOrganism;
    if (!current || !name || isRunningRef.current || isStepPending ||
        !selected || selected.id !== focusedOrganismIdRef.current ||
        !current.organisms.some(o => o.id === selected.id) ||
        founderPool.length >= MAX_FOUNDERS || hasFounder(founderPool, selected.genome)) return;
    updateFounders([...founderPool, {
      genome: selected.genome,
      organism_id: selected.id,
      generation: selected.generation,
      source_turn: current.turn,
      source_world: name,
    }]);
  }, [focusedOrganism, founderPool, isStepPending, updateFounders]);

  const deleteFounderEntry = useCallback(
    (index: number) => updateFounders(founderPool.filter((_, i) => i !== index)),
    [founderPool, updateFounders],
  );

  const clearFounderPool = useCallback(() => updateFounders([]), [updateFounders]);

  // --- Effects --------------------------------------------------------------

  // Load a persisted world (or create a fresh one) on mount.
  useEffect(() => {
    // Run once, even under React 18 StrictMode's double-invoke, so we don't race
    // two `createWorld` calls and leave a stray world file on disk.
    if (initStartedRef.current) return;
    initStartedRef.current = true;
    void (async () => {
      const persisted = loadPersistedWorldName();
      if (persisted) {
        try {
          const view = await worldClient.getSnapshot(persisted);
          adoptWorld(persisted, view);
          return;
        } catch {
          clearPersistedWorldName();
        }
      }
      await createWorld();
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => () => {
    const socket = wsRef.current;
    wsRef.current = null;
    socket?.close();
  }, []);

  // Sample the renderer's live world into overview/chart state while running.
  useEffect(() => {
    if (!isRunning) return;
    const id = window.setInterval(syncFromRenderer, OVERVIEW_SAMPLE_INTERVAL_MS);
    return () => window.clearInterval(id);
  }, [isRunning, syncFromRenderer]);

  return useMemo(
    () => ({
      worldName,
      snapshot,
      liveMetrics,
      founderPool,
      speciesPopulationHistory,
      focusedOrganismId,
      focusedOrganism,
      activeActionNeuronId,
      isRunning,
      isStepPending,
      speedLevels: SPEED_LEVELS,
      speedLevelIndex,
      savedTurn,
      revision,
      errorText,
      registerRenderer,
      openWorld,
      createWorld,
      saveFounder,
      toggleRun,
      setSpeedLevelIndex,
      step,
      focusOrganism,
      focusOrganismById,
      defocusOrganism,
      deleteFounderEntry,
      clearFounderPool,
    }),
    [
      worldName,
      snapshot,
      liveMetrics,
      founderPool,
      speciesPopulationHistory,
      focusedOrganismId,
      focusedOrganism,
      activeActionNeuronId,
      isRunning,
      isStepPending,
      speedLevelIndex,
      savedTurn,
      revision,
      errorText,
      registerRenderer,
      openWorld,
      createWorld,
      saveFounder,
      toggleRun,
      setSpeedLevelIndex,
      step,
      focusOrganism,
      focusOrganismById,
      defocusOrganism,
      deleteFounderEntry,
      clearFounderPool,
    ],
  );
}
