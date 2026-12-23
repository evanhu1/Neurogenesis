import { useEffect, useRef, useState } from 'react';
import { DEFAULT_VISIBILITY, WorldRenderer, type RenderVisibility } from '../../rendering/WorldRenderer';
import { Button, Chevron, CloseIcon, Popover } from '../../ui/controls';
import { lately } from '../../ui/diary';
import { int } from '../../ui/format';
import { byIntent, INTENTS, intentOf, isHunter, type Intent } from '../../ui/intent';
import { findOrganism } from '../../world';
import type { WorldOrganismState } from '../../types';
import { loadPersistedWorldName } from '../sim/storage';
import type { WorldController } from '../sim/hooks/useWorld';
import { useTour } from './useTour';

const layers = [
  ['organisms', 'Organisms'],
  ['food', 'Food'],
  ['trails', 'Trails, colored by what each organism is doing'],
  ['pulls', 'Pulls on the selected organism'],
] as const;

const controls = [
  ['Orbit', 'Drag'],
  ['Pan', 'Right-drag'],
  ['Zoom', 'Scroll'],
  ['Follow an organism', 'Click it'],
  ['Stop following', 'Esc'],
  ['Run or pause', 'Space'],
  ['Advance one turn', 'Right arrow'],
] as const;

function Activities({ organisms, onFollow }: {
  organisms: WorldOrganismState[];
  onFollow: (id: number) => void;
}) {
  const groups = byIntent(organisms);
  return (
    <ul className="absolute bottom-4 left-4 rounded-lg bg-hull/75 p-1.5 backdrop-blur-sm" aria-label="What the organisms are doing">
      {(Object.keys(INTENTS) as Intent[]).map((intent) => {
        const group = groups.get(intent);
        return (
          <li key={intent}>
            <button type="button" disabled={!group} onClick={() => group && onFollow(group.best.id)}
              title="Follow the one doing this most strongly"
              className="flex w-full items-center gap-2 rounded px-2 py-1 text-left transition-colors hover:bg-ledge disabled:opacity-40">
              <span className="h-2 w-2 rounded-full" style={{ background: INTENTS[intent].color }} />
              {INTENTS[intent].label}
              <span className="ml-auto pl-4 tabular-nums text-mist">{int(group?.count ?? 0)}</span>
            </button>
          </li>
        );
      })}
    </ul>
  );
}

const chip = 'h-9 rounded-md bg-hull/80 px-3 backdrop-blur-sm transition-colors hover:bg-ledge';

export function WorldView({ world }: { world: WorldController }) {
  const { registerRenderer, focusOrganism, defocusOrganism, focusedOrganismId, snapshot, pending } = world;
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<WorldRenderer | null>(null);
  const hoverLabel = useRef<HTMLDivElement | null>(null);
  const [overview, setOverview] = useState(false);
  const [hover, setHover] = useState<number | null>(null);
  const [unsupported, setUnsupported] = useState(false);
  const [visible, setVisible] = useState<RenderVisibility>(DEFAULT_VISIBILITY);
  const { touring, setTouring, caption } = useTour(world);

  useEffect(() => {
    if (!canvasRef.current) return;
    let renderer: WorldRenderer;
    try {
      renderer = new WorldRenderer(canvasRef.current, {
        onPick: (id) => {
          setTouring(false);
          if (id != null) focusOrganism(id);
          else defocusOrganism();
        },
        onHover: setHover,
        onOverviewChange: setOverview,
      });
    } catch (err) {
      console.error(err);
      setUnsupported(true);
      return;
    }
    rendererRef.current = renderer;
    registerRenderer(renderer);
    return () => {
      registerRenderer(null);
      renderer.dispose();
      rendererRef.current = null;
    };
  }, [registerRenderer, focusOrganism, defocusOrganism, setTouring]);

  useEffect(() => {
    rendererRef.current?.setVisibility(visible);
  }, [visible]);

  useEffect(() => {
    if (focusedOrganismId == null) return;
    setVisible((old) => old.organisms ? old : { ...old, organisms: true });
    const release = (e: KeyboardEvent) => {
      if (e.key !== 'Escape' || document.querySelector('dialog[open]')) return;
      setTouring(false);
      defocusOrganism();
    };
    window.addEventListener('keydown', release);
    return () => window.removeEventListener('keydown', release);
  }, [focusedOrganismId, defocusOrganism, setTouring]);

  const hovered = findOrganism(snapshot, hover);
  const deed = focusedOrganismId != null && snapshot ? lately(world.diary, snapshot.turn) : null;
  const story = world.epitaph ?? caption;

  function toggleOverview() {
    setTouring(false);
    defocusOrganism();
    rendererRef.current?.resetCamera(!overview);
  }

  return (
    <div className="relative h-full w-full overflow-hidden"
      onPointerMove={(e) => {
        const box = e.currentTarget.getBoundingClientRect();
        if (hoverLabel.current) {
          hoverLabel.current.style.transform = `translate(${e.clientX - box.left + 14}px, ${e.clientY - box.top + 14}px)`;
        }
      }}>
      <canvas ref={canvasRef} id="world-canvas"
        aria-label="Three-dimensional world. Drag to orbit, right-drag to pan, scroll to zoom, click an organism to follow it."
        className="block h-full w-full touch-none select-none" />
      <div ref={hoverLabel} hidden={hover == null}
        className="pointer-events-none absolute left-0 top-0 rounded bg-hull/90 px-2 py-0.5 text-xs tabular-nums">
        {hovered && `${isHunter(hovered) ? 'Hunter' : 'Grazer'} ${hovered.id}, ${INTENTS[intentOf(hovered)].label.toLowerCase()}`}
      </div>

      {unsupported ? (
        <p className="absolute inset-0 grid place-items-center">This browser cannot show the world. Turn on hardware acceleration, then reload.</p>
      ) : !snapshot && (
        <div className="absolute inset-0 grid place-content-center justify-items-center gap-3">
          {pending || !world.errorText ? <p className="text-mist">{pending === 'creating' ? 'Creating a world…' : 'Opening the world…'}</p> : <>
            <p className="text-lg">No world is open</p>
            {loadPersistedWorldName()
              ? <Button kind="primary" onClick={() => location.reload()}>Try again</Button>
              : <Button kind="primary" onClick={() => void world.createWorld()}>Create a world</Button>}
          </>}
        </div>
      )}

      {snapshot && <Activities organisms={snapshot.organisms} onFollow={(id) => {
        setTouring(false);
        focusOrganism(id);
      }} />}
      {snapshot && (
        <div className="absolute right-4 top-4 flex gap-2">
          <button type="button" onClick={() => setTouring(!touring)} aria-pressed={touring}
            title="Follow one interesting organism after another"
            className={`${chip} aria-pressed:text-lamp`}>Tour</button>
          <button type="button" onClick={toggleOverview} aria-pressed={overview}
            className={`${chip} aria-pressed:text-lamp`}>Whole world</button>
          <Popover align="right" className="w-72 p-4" trigger={<>View <Chevron /></>}>
            {() => <>
              <h3 className="mb-2 font-semibold">Show</h3>
              {layers.map(([key, label]) => (
                <label key={key} className="flex items-center gap-2 py-1">
                  <input type="checkbox" className="accent-lamp" checked={visible[key]} onChange={() => {
                    if (key === 'organisms' && visible.organisms) defocusOrganism();
                    setVisible(v => ({ ...v, [key]: !v[key] }));
                  }} />
                  {label}
                </label>
              ))}
              <h3 className="mb-2 mt-4 font-semibold">Controls</h3>
              <dl className="space-y-1">
                {controls.map(([what, how]) => (
                  <div key={what} className="flex justify-between"><dt className="text-mist">{what}</dt><dd>{how}</dd></div>
                ))}
              </dl>
            </>}
          </Popover>
        </div>
      )}

      {deed && (
        <p className="pointer-events-none absolute left-1/2 top-1/2 -translate-x-1/2 translate-y-20 rounded bg-hull/75 px-2.5 py-1 font-semibold backdrop-blur-sm">{deed}</p>
      )}

      {story && (
        <p role="status" className="absolute bottom-4 left-1/2 w-max max-w-[calc(100%-32rem)] -translate-x-1/2 rounded-lg bg-hull/90 px-4 py-2.5 tabular-nums backdrop-blur-sm">{story}</p>
      )}

      {world.errorText && (
        <div role="alert" className="absolute bottom-4 right-4 flex max-w-[min(560px,calc(100%-18rem))] items-start gap-3 rounded-lg bg-hull py-3 pl-4 pr-2 shadow-[0_16px_48px_rgba(8,7,10,0.55)]">
          <p className="max-h-32 min-w-0 overflow-auto text-alarm [overflow-wrap:anywhere]">{world.errorText}</p>
          <Button kind="bare" className="!h-6 !px-1.5" aria-label="Dismiss" onClick={world.dismissError}><CloseIcon /></Button>
        </div>
      )}
    </div>
  );
}
