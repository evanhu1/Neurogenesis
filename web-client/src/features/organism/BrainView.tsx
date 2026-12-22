import { useEffect, useRef, useState } from 'react';
import { BrainRenderer } from '../../rendering/BrainRenderer';
import type { OrganismState } from '../../types';
import { Button, CloseIcon, Section } from '../../ui/controls';

type Props = { organism: OrganismState; activeActionNeuronId: number | null };

function BrainCanvas({ organism, activeActionNeuronId, interactive, allInputs }: Props & {
  interactive: boolean;
  allInputs: boolean;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<BrainRenderer | null>(null);
  useEffect(() => {
    const renderer = new BrainRenderer(canvasRef.current!, interactive);
    rendererRef.current = renderer;
    return () => {
      renderer.dispose();
      rendererRef.current = null;
    };
  }, [interactive]);
  useEffect(() => {
    const { brain } = organism;
    const sensory = allInputs ? brain.sensory : brain.sensory.filter(s => s.synapses.length > 0);
    rendererRef.current?.setBrain({ ...brain, sensory }, activeActionNeuronId, organism.genome.brain.action_biases, organism.id);
  }, [organism, activeActionNeuronId, allInputs, interactive]);
  return (
    <canvas ref={canvasRef} role="img" aria-label={`Neural network of organism ${organism.id}`}
      className={`block h-full w-full ${interactive ? 'cursor-grab active:cursor-grabbing' : ''}`} />
  );
}

function Key() {
  return (
    <div className="flex gap-4 text-xs text-mist">
      <span className="flex items-center gap-1.5"><span className="h-0.5 w-4 bg-sea" />Excites</span>
      <span className="flex items-center gap-1.5"><span className="h-0.5 w-4 bg-ember" />Inhibits</span>
      <span className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full bg-lamp" />Chosen action</span>
    </div>
  );
}

export function BrainView(props: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [expanded, setExpanded] = useState(false);
  const [allInputs, setAllInputs] = useState(false);
  const inputs = props.organism.brain.sensory.filter(s => s.synapses.length > 0).length;
  const height = Math.max(340, Math.min(620, 40 + inputs * 34));
  const expand = () => {
    dialog.current?.showModal();
    setExpanded(true);
  };
  return (
    <Section title="Brain" aside={<Button className="!h-7 !px-2.5 text-xs" onClick={expand}>Expand</Button>}>
      <div className="-mx-2 cursor-zoom-in" style={{ height }} onClick={expand}>
        <BrainCanvas {...props} interactive={false} allInputs={false} />
      </div>
      <Key />
      <dialog ref={dialog} onClose={() => setExpanded(false)} onClick={e => { if (e.target === dialog.current) dialog.current.close(); }}
        className="h-[92vh] w-[min(1280px,94vw)] max-w-none rounded-lg bg-hull p-0 text-foam">
        {expanded && (
          <div className="flex h-full flex-col">
            <header className="flex items-center gap-6 py-3 pl-5 pr-3">
              <h2 className="text-lg font-semibold">Brain of organism {props.organism.id}</h2>
              <Key />
              <label className="ml-auto flex items-center gap-2">
                <input type="checkbox" className="accent-lamp" checked={allInputs} onChange={e => setAllInputs(e.target.checked)} />
                Show unconnected inputs
              </label>
              <Button kind="bare" className="!px-2" aria-label="Close" onClick={() => dialog.current?.close()}><CloseIcon /></Button>
            </header>
            <div className="min-h-0 flex-1"><BrainCanvas {...props} interactive allInputs={allInputs} /></div>
            <p className="px-5 py-3 text-xs text-mist">Drag to move. Scroll to zoom in to the weight of each connection.</p>
          </div>
        )}
      </dialog>
    </Section>
  );
}
