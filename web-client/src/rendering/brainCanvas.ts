import type { BrainState, NeuronId, SensoryNeuronState, SynapseEdge } from '../types';
import { words } from '../ui/format';

export type BrainTransform = { x: number; y: number; scale: number };

const NODE_RADIUS = 10;
const FONT = '"Hanken Grotesk Variable", sans-serif';
const HULL = '#0b2430', FOAM = '#e4f0ef', MIST = '#98b4bb', LAMP = '#f5e0a6';
const EXCITE = '#4f9fdb', INHIBIT = '#d9743f';
const CHANNELS = { Red: '#e8685f', Green: '#4fae6c', Blue: '#5b8cf0', Shape: FOAM };

const receptorLabels: Partial<Record<SensoryNeuronState['receptor_type'], string>> = {
  ContactAhead: 'Contact ahead',
  EnergyDelta: 'Energy change',
  ReproductionReady: 'Can reproduce',
  LastActionForward: 'Just moved',
  LastActionEat: 'Just ate',
};

type BrainNode = {
  id: NeuronId;
  synapses?: readonly SynapseEdge[];
  type: 'sensory' | 'inter' | 'action';
  label?: string;
  color: string;
  value: number;
  bias?: number;
  x: number;
  y: number;
  timeConstant?: number;
  isActive: boolean;
};

export type BrainLayout = {
  positions: ReadonlyMap<NeuronId, BrainNode>;
  bounds: { minX: number; minY: number; maxX: number; maxY: number };
};

export function computeBrainLayout(
  brain: BrainState,
  activeActionNeuronId: NeuronId | null,
  actionBiases: readonly number[],
): BrainLayout {
  const positions = new Map<NeuronId, BrainNode>();
  const columns = Math.ceil(brain.inter.length / 9);
  const end = 254 + Math.max(0, columns - 1) * 144;
  const height = Math.max(488, (brain.sensory.length - 1) * 54,
    (Math.min(9, brain.inter.length) - 1) * 84);
  const y = (index: number, count: number) => count === 1 ? height / 2 : height * index / (count - 1);
  brain.sensory.forEach((s, i) => {
    const label = s.receptor_type === 'Vision'
      ? `${words(s.sector)}, ${s.channel.toLowerCase()}`
      : receptorLabels[s.receptor_type] ?? s.receptor_type;
    positions.set(s.neuron.neuron_id, {
      id: s.neuron.neuron_id, type: 'sensory', label, color: s.receptor_type === 'Vision' ? CHANNELS[s.channel] : MIST, value: s.neuron.activation, synapses: s.synapses,
      x: 0, y: y(i, brain.sensory.length), isActive: false,
    });
  });
  brain.inter.forEach((h, i) => {
    const col = Math.floor(i / 9);
    positions.set(h.neuron.neuron_id, {
      id: h.neuron.neuron_id, type: 'inter', color: MIST, value: h.neuron.activation, bias: h.neuron.bias,
      timeConstant: timeConstantFromAlpha(h.alpha), synapses: h.synapses,
      x: 127 + col * 144, y: y(i % 9, Math.min(9, brain.inter.length - col * 9)), isActive: false,
    });
  });
  brain.action.forEach((a, i) => {
    positions.set(a.neuron_id, {
      id: a.neuron_id, type: 'action', label: words(a.action_type), color: FOAM, value: a.logit, bias: actionBiases[i],
      x: end, y: y(i, brain.action.length), isActive: activeActionNeuronId === a.neuron_id,
    });
  });
  return { positions, bounds: { minX: -188, minY: -28, maxX: end + 142, maxY: height + 56 } };
}

function timeConstantFromAlpha(alpha: number): number {
  if (!Number.isFinite(alpha)) return Number.POSITIVE_INFINITY;

  const oneMinusAlpha = 1 - alpha;
  if (oneMinusAlpha <= 0) return 0;
  if (oneMinusAlpha >= 1) return Number.POSITIVE_INFINITY;

  const logTerm = Math.log(oneMinusAlpha);
  if (!Number.isFinite(logTerm) || logTerm === 0) return Number.POSITIVE_INFINITY;

  return -1 / logTerm;
}

function formatTimeConstant(timeConstant: number): string {
  if (!Number.isFinite(timeConstant)) return '\u221e';
  return timeConstant.toFixed(2);
}

export function zoomToFitBrain(
  layout: BrainLayout,
  canvasW: number,
  canvasH: number,
): BrainTransform {
  const { bounds } = layout;
  const padding = 6;
  const contentW = bounds.maxX - bounds.minX + padding * 2;
  const contentH = bounds.maxY - bounds.minY + padding * 2;
  const fitScale = Math.min(canvasW / contentW, canvasH / contentH);
  const scale = Math.min(fitScale, 3);
  const cx = (bounds.minX + bounds.maxX) / 2;
  const cy = (bounds.minY + bounds.maxY) / 2;
  return {
    x: canvasW / 2 - cx * scale,
    y: canvasH / 2 - cy * scale,
    scale,
  };
}

export function renderBrain(
  ctx: CanvasRenderingContext2D,
  layout: BrainLayout | null,
  transform: BrainTransform,
  showValues: boolean,
) {
  const { canvas } = ctx;
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);

  if (!layout) return;

  const { positions } = layout;
  const { scale } = transform;

  ctx.save();
  ctx.translate(transform.x, transform.y);
  ctx.scale(scale, scale);

  const cssScale = scale * canvas.clientWidth / canvas.width;
  const showWeightLabels = showValues && cssScale > 1.7;
  const showMetrics = showValues && cssScale > 0.62;

  const drawWeightLabel = (x: number, y: number, { weight, eligibility }: SynapseEdge) => {
    const wLabel = weight.toFixed(2);
    const eLabel = `trace ${eligibility.toFixed(2)}`;
    ctx.font = `10px ${FONT}`;
    const weightWidth = ctx.measureText(wLabel).width;
    const eligibilityWidth = ctx.measureText(eLabel).width;
    const boxWidth = Math.max(weightWidth, eligibilityWidth) + 4;
    ctx.fillStyle = 'rgba(11, 36, 48, 0.9)';
    ctx.fillRect(x - boxWidth / 2, y - 7, boxWidth, 26);

    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = weight >= 0 ? '#8cc6f2' : '#ffab8a';
    ctx.fillText(wLabel, x, y);
    ctx.fillStyle = MIST;
    ctx.fillText(eLabel, x, y + 12);
    ctx.textAlign = 'start';
    ctx.textBaseline = 'alphabetic';
  };

  const drawDirectedSynapse = (
    pre: { x: number; y: number },
    post: { x: number; y: number },
    color: string,
    lineWidth: number,
  ) => {
    const vx = post.x - pre.x;
    const vy = post.y - pre.y;
    const length = Math.hypot(vx, vy);
    if (length < 1) return;

    const ux = vx / length;
    const uy = vy / length;
    const nx = -uy;
    const ny = ux;

    const arrowLength = Math.max(6, lineWidth * 4);
    const arrowHalfWidth = Math.max(3, lineWidth * 2.2);

    const tipX = post.x - ux * (NODE_RADIUS + 1);
    const tipY = post.y - uy * (NODE_RADIUS + 1);
    const baseX = tipX - ux * arrowLength;
    const baseY = tipY - uy * arrowLength;

    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    ctx.moveTo(pre.x, pre.y);
    ctx.lineTo(baseX, baseY);
    ctx.stroke();

    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(tipX, tipY);
    ctx.lineTo(baseX + nx * arrowHalfWidth, baseY + ny * arrowHalfWidth);
    ctx.lineTo(baseX - nx * arrowHalfWidth, baseY - ny * arrowHalfWidth);
    ctx.closePath();
    ctx.fill();
  };

  const drawSelfSynapse = (
    node: { x: number; y: number },
    color: string,
    lineWidth: number,
  ) => {
    const startX = node.x;
    const startY = node.y + NODE_RADIUS + 1;
    const endX = node.x;
    const endY = node.y - NODE_RADIUS - 1;
    const loopLeft = 42;
    const loopDown = 38;
    const loopUp = 38;
    const c1x = node.x - loopLeft;
    const c1y = node.y + loopDown;
    const c2x = node.x - loopLeft;
    const c2y = node.y - loopUp;

    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    ctx.moveTo(startX, startY);
    ctx.bezierCurveTo(c1x, c1y, c2x, c2y, endX, endY);
    ctx.stroke();

    const tipX = endX;
    const tipY = endY;
    const tangentX = endX - c2x;
    const tangentY = endY - c2y;
    const tangentLen = Math.hypot(tangentX, tangentY) || 1;
    const tx = tangentX / tangentLen;
    const ty = tangentY / tangentLen;
    const nx = -ty;
    const ny = tx;
    const arrowLen = Math.max(5, lineWidth * 3.5);
    const arrowHW = Math.max(2.5, lineWidth * 2);

    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(tipX, tipY);
    ctx.lineTo(tipX - tx * arrowLen + nx * arrowHW, tipY - ty * arrowLen + ny * arrowHW);
    ctx.lineTo(tipX - tx * arrowLen - nx * arrowHW, tipY - ty * arrowLen - ny * arrowHW);
    ctx.closePath();
    ctx.fill();
  };

  ctx.lineWidth = 1;
  for (const pre of positions.values()) {
    if (!pre.synapses) continue;
    for (const synapse of pre.synapses) {
      const post = positions.get(synapse.post_neuron_id);
      if (!post) continue;
      const strokeColor = synapse.weight >= 0 ? EXCITE : INHIBIT;
      const strokeWidth = Math.max(1.3, Math.min(5, Math.abs(synapse.weight) * 2.8));
      if (pre.id === post.id) {
        drawSelfSynapse(pre, strokeColor, strokeWidth);
        if (showWeightLabels) drawWeightLabel(pre.x - 50, pre.y - 2, synapse);
      } else {
        drawDirectedSynapse(pre, post, strokeColor, strokeWidth);
        if (showWeightLabels) {
          const dx = post.x - pre.x;
          const dy = post.y - pre.y;
          const length = Math.hypot(dx, dy) || 1;
          const x = (pre.x + post.x) / 2 - (dy / length) * 7;
          const y = (pre.y + post.y) / 2 + (dx / length) * 7;
          drawWeightLabel(x, y, synapse);
        }
      }
    }
  }

  for (const node of positions.values()) {
    ctx.beginPath();
    ctx.arc(node.x, node.y, NODE_RADIUS, 0, Math.PI * 2);
    ctx.fillStyle = HULL;
    ctx.fill();
    const color = node.isActive ? LAMP : node.color;
    ctx.globalAlpha = node.type === 'action' ? Number(node.isActive) : Math.min(1, Math.abs(node.value));
    ctx.fillStyle = color;
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.stroke();

    const isInput = node.type === 'sensory';
    const x = node.x + (isInput ? -17 : 17);
    ctx.textAlign = isInput ? 'right' : 'left';
    if (node.label) {
      ctx.fillStyle = node.isActive ? LAMP : FOAM;
      ctx.font = `${node.isActive ? 700 : 400} 18px ${FONT}`;
      ctx.fillText(node.label, x, node.y + 5, isInput ? 165 : 124);
    }
    if (showMetrics) {
      ctx.font = `14px ${FONT}`;
      ctx.fillStyle = MIST;
      const metricsY = node.y + (node.label ? 23 : 5);
      const print = (text: string, y: number) => {
        ctx.strokeStyle = HULL;
        ctx.lineWidth = 5;
        ctx.lineJoin = 'round';
        ctx.strokeText(text, x, y);
        ctx.fillText(text, x, y);
      };
      const valueLabel = node.type === 'action' ? 'score' : 'activation';
      print(`${valueLabel} ${node.value.toFixed(2)}`, metricsY);
      if (node.bias != null) print(`bias ${node.bias.toFixed(2)}`, metricsY + 16);
      if (node.timeConstant != null) print(`τ ${formatTimeConstant(node.timeConstant)}`, metricsY + 32);
    }
  }

  ctx.restore();
}
