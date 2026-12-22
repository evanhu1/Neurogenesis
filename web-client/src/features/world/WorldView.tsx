import { useEffect, useRef, useState } from 'react';
import { DEFAULT_VISIBILITY, WorldRenderer, type RenderVisibility } from '../../rendering/WorldRenderer';
import { Button, Chevron, CloseIcon, Popover } from '../../ui/controls';
import { loadPersistedWorldName } from '../sim/storage';
import type { WorldController } from '../sim/hooks/useWorld';

const layers = [
  ['organisms', 'Organisms'],
  ['plants', 'Food'],
  ['vision', 'Field of view of the selected organism'],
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

const chip = 'h-9 rounded-md bg-hull/80 px-3 backdrop-blur-sm transition-colors hover:bg-ledge';

export function WorldView({ world }: { world: WorldController }) {
  const { registerRenderer, focusOrganism, defocusOrganism, focusedOrganismId, snapshot, pending, lineageSlots } = world;
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<WorldRenderer | null>(null);
  const hoverLabel = useRef<HTMLDivElement | null>(null);
  const [overview, setOverview] = useState(false);
  const [hover, setHover] = useState<number | null>(null);
  const [unsupported, setUnsupported] = useState(false);
  const [byLineage, setByLineage] = useState(false);
  const [visible, setVisible] = useState<RenderVisibility>(DEFAULT_VISIBILITY);

  useEffect(() => {
    if (!canvasRef.current) return;
    let renderer: WorldRenderer;
    try {
      renderer = new WorldRenderer(canvasRef.current, {
        onPick: (id) => id != null ? focusOrganism(id) : defocusOrganism(),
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
  }, [registerRenderer, focusOrganism, defocusOrganism]);

  useEffect(() => {
    rendererRef.current?.setVisibility(visible);
  }, [visible]);

  useEffect(() => {
    rendererRef.current?.setLineageSlots(byLineage ? lineageSlots : null);
  }, [byLineage, lineageSlots]);

  useEffect(() => {
    if (focusedOrganismId == null) return;
    setVisible((old) => old.organisms ? old : { ...old, organisms: true });
    const release = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !document.querySelector('dialog[open]')) defocusOrganism();
    };
    window.addEventListener('keydown', release);
    return () => window.removeEventListener('keydown', release);
  }, [focusedOrganismId, defocusOrganism]);

  function toggleOverview() {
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
        Organism {hover}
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

      {snapshot && (
        <div className="absolute right-4 top-4 flex gap-2">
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
              <h3 className="mb-2 mt-4 font-semibold">Color organisms by</h3>
              <div className="flex gap-4">
                {([['Body color', false], ['Lineage', true]] as const).map(([label, value]) => (
                  <label key={label} className="flex items-center gap-2">
                    <input type="radio" name="organism-color" className="accent-lamp" checked={byLineage === value}
                      onChange={() => setByLineage(value)} />
                    {label}
                  </label>
                ))}
              </div>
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

      {world.errorText && (
        <div role="alert" className="absolute bottom-4 left-4 flex max-w-[min(560px,calc(100%-2rem))] items-start gap-3 rounded-lg bg-hull py-3 pl-4 pr-2 shadow-[0_16px_48px_rgba(8,7,10,0.55)]">
          <p className="max-h-32 min-w-0 overflow-auto text-alarm [overflow-wrap:anywhere]">{world.errorText}</p>
          <Button kind="bare" className="!h-6 !px-1.5" aria-label="Dismiss" onClick={world.dismissError}><CloseIcon /></Button>
        </div>
      )}
    </div>
  );
}
