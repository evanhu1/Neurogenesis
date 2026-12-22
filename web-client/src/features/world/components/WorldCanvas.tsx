import { useEffect, useRef, useState } from 'react';
import { findOrganism } from '../../../world';
import { WorldRenderer } from '../../../rendering/WorldRenderer';
import type { RenderVisibility } from '../../../rendering/worldCanvas';
import type { WorldController } from '../../sim/hooks/useWorld';

const layers = [
  ['organisms', 'Organisms', '#88c9ff'],
  ['plants', 'Food', '#8be496'],
  ['terrain', 'Terrain', '#ff9486'],
  ['vision', 'Vision', '#61ead7'],
] as const;

type Props = Pick<WorldController,
  'registerRenderer' | 'focusOrganism' | 'defocusOrganism' | 'focusedOrganismId' | 'snapshot' | 'worldName'>;

export function WorldCanvas({ registerRenderer, focusOrganism, defocusOrganism, focusedOrganismId, snapshot, worldName }: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<WorldRenderer | null>(null);
  const [overview, setOverview] = useState(false);
  const [hover, setHover] = useState<number | null>(null);
  const [error, setError] = useState(false);
  const [visible, setVisible] = useState<RenderVisibility>({
    organisms: true, plants: true, terrain: true, vision: true,
  });

  useEffect(() => {
    if (!canvasRef.current) return;
    let renderer: WorldRenderer;
    try {
      renderer = new WorldRenderer(canvasRef.current, {
        onPick: (id) => id != null ? focusOrganism(id) : defocusOrganism(),
        onHover: setHover,
      });
    } catch (err) {
      console.error(err);
      setError(true);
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
    if (focusedOrganismId == null) return;
    setOverview(false);
    setVisible((old) => old.organisms ? old : { ...old, organisms: true });
    const release = (e: KeyboardEvent) => {
      if (e.key === 'Escape') defocusOrganism();
    };
    window.addEventListener('keydown', release);
    return () => window.removeEventListener('keydown', release);
  }, [focusedOrganismId, defocusOrganism]);

  useEffect(() => { setOverview(false); }, [worldName]);

  function reset(all: boolean) {
    defocusOrganism();
    rendererRef.current?.resetCamera(all);
    setOverview(all);
  }

  const selected = focusedOrganismId != null;
  const focused = findOrganism(snapshot, focusedOrganismId);
  const badge = 'rounded-xl border border-white/15 bg-[#061b26]/80 shadow-md backdrop-blur-md';
  return (
    <div className="relative h-full w-full overflow-hidden text-white">
      <canvas ref={canvasRef} id="world-canvas"
        aria-label="Continuous three-dimensional world. Drag to orbit, right-drag to pan, scroll to zoom, click an organism to follow it."
        className="block h-full w-full cursor-grab touch-none select-none active:cursor-grabbing"
      />
      {error ? (
        <p className="absolute inset-8 grid place-items-center text-center text-sm">
          WebGL 2 is unavailable. Enable hardware acceleration to see the world.
        </p>
      ) : !snapshot ? (
        <p className="absolute inset-0 grid place-items-center text-sm text-white/80">Loading world…</p>
      ) : (
        <>
          <div className="absolute inset-x-3 top-3 flex flex-wrap items-start justify-between gap-2">
            <div className={`${badge} flex items-center p-1 text-xs font-medium`}>
              <button onClick={() => reset(false)} aria-pressed={!overview && !selected}
                className="rounded-lg px-3 py-1.5 text-white/80 hover:bg-white/10 aria-pressed:bg-white/15 aria-pressed:text-white">
                Habitat
              </button>
              <button onClick={() => reset(true)} aria-pressed={overview}
                className="rounded-lg px-3 py-1.5 text-white/80 hover:bg-white/10 aria-pressed:bg-white/15 aria-pressed:text-white">
                Overview
              </button>
            </div>
            {selected ? (
              <button onClick={defocusOrganism} title="Stop following (Esc)"
                className={`${badge} flex items-center gap-2 px-3 py-2 text-xs text-teal-100`}>
                <span className="h-2 w-2 rounded-full border border-current" />
                Following #{focusedOrganismId} <span aria-hidden>×</span>
              </button>
            ) : (
              <div className={`${badge} pointer-events-none px-3 py-2 font-mono text-[11px] text-white/80`}>
                {hover != null ? `Inspect #${hover}` : `${snapshot.config.world_width}³ · periodic`}
              </div>
            )}
          </div>

          <div className="pointer-events-none absolute inset-x-2 bottom-3 flex flex-col items-center gap-2">
            <div className="rounded-lg bg-[#031923]/70 px-2.5 py-1 text-center text-[11px] text-white/90">
              {focused && visible.vision
                ? `${snapshot.vision_half_angle_deg * 2}° vision · ${focused.vision_distance} units · Esc to release`
                : 'Drag to orbit · Right-drag to pan · Scroll to zoom · Click to inspect'}
            </div>
            <div className={`${badge} pointer-events-auto flex max-w-full flex-wrap justify-center gap-0.5 p-1`}>
              {layers.map(([key, label, color]) => (
                <button
                  key={key} type="button" aria-pressed={visible[key]}
                  title={key === 'vision' ? 'Show the selected organism’s field of vision' : `Show ${label.toLowerCase()}`}
                  onClick={() => {
                    if (key === 'organisms' && visible.organisms && selected) defocusOrganism();
                    setVisible((v) => ({ ...v, [key]: !v[key] }));
                  }}
                  className="flex items-center gap-1.5 rounded-lg px-2 py-1.5 text-[11px] font-medium text-white/55 transition hover:bg-white/10 aria-pressed:text-white md:px-2.5 md:text-xs">
                  <span className="h-2 w-2 rounded-full border" style={{
                    background: visible[key] ? color : 'transparent', borderColor: visible[key] ? color : '#ffffff55',
                  }} />
                  {label}
                </button>
              ))}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
