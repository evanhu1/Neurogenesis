import { CockpitPanel } from './features/cockpit/CockpitPanel';
import { ControlPanel } from './features/control_panel/ControlPanel';
import { useWorld } from './features/sim/hooks/useWorld';
import { WorldCanvas } from './features/world/components/WorldCanvas';

export default function App() {
  const world = useWorld();
  return (
    <div className="min-h-dvh bg-page p-2 text-ink sm:p-3 lg:h-dvh">
      <div className="mx-auto grid h-full max-w-[2100px] gap-3 max-lg:grid-cols-1 sm:max-lg:grid-cols-2 lg:grid-cols-[270px_minmax(0,1fr)_312px] xl:grid-cols-[288px_minmax(0,1fr)_350px] 2xl:grid-cols-[310px_minmax(0,1fr)_380px]">
        <div className="min-h-0 min-w-0"><ControlPanel world={world} /></div>
        <main className="relative min-h-0 min-w-0 overflow-hidden rounded-2xl bg-water shadow-panel max-lg:order-first max-lg:col-span-full max-lg:h-[62dvh]">
          <WorldCanvas
            registerRenderer={world.registerRenderer} focusOrganism={world.focusOrganism}
            defocusOrganism={world.defocusOrganism} focusedOrganismId={world.focusedOrganismId}
            worldName={world.worldName} snapshot={world.snapshot}
          />
        </main>
        <div className="min-h-0 min-w-0 max-lg:h-[760px]"><CockpitPanel world={world} /></div>
      </div>
    </div>
  );
}
