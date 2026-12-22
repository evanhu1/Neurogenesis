import type { BrainState } from '../types';

export type BrainTransform = { x: number; y: number; scale: number };

const NODE_RADIUS = 10;

type BrainNode = {
  id: number;
  type: 'sensory' | 'inter' | 'action';
  label?: string;
  value: number;
  bias?: number;
  x: number;
  y: number;
  timeConstant?: number;
  isActive: boolean;
};

export type BrainLayout = {
  positions: Map<number, BrainNode>;
  bounds: { minX: number; minY: number; maxX: number; maxY: number };
};

export function computeBrainLayout(
  brain: BrainState,
  activeActionNeuronId: number | null,
  actionBiases: number[] = [],
): BrainLayout {
  const positions = new Map<number, BrainNode>();
  const columns = Math.ceil(brain.inter.length / 9);
  const end = 254 + Math.max(0, columns - 1) * 144;
  const height = Math.max(488, (brain.sensory.length - 1) * 54,
    (Math.min(9, brain.inter.length) - 1) * 84);
  const y = (index: number, count: number) => count === 1 ? height / 2 : height * index / (count - 1);
  brain.sensory.forEach((s, i) => {
    const label = s.receptor_type === 'Vision'
      ? `${s.sector} · ${s.channel}`
      : s.receptor_type === 'ReproductionReady'
        ? 'Ready to split'
        : s.receptor_type.replace('LastAction', 'Prev. ');
    positions.set(s.neuron.neuron_id, {
      id: s.neuron.neuron_id, type: 'sensory', label, value: s.neuron.activation,
      x: 0, y: y(i, brain.sensory.length), isActive: false,
    });
  });
  brain.inter.forEach((h, i) => {
    const col = Math.floor(i / 9);
    positions.set(h.neuron.neuron_id, {
      id: h.neuron.neuron_id, type: 'inter', value: h.neuron.activation, bias: h.neuron.bias,
      timeConstant: timeConstantFromAlpha(h.alpha),
      x: 127 + col * 144, y: y(i % 9, Math.min(9, brain.inter.length - col * 9)), isActive: false,
    });
  });
  brain.action.forEach((a, i) => {
    positions.set(a.neuron_id, {
      id: a.neuron_id, type: 'action', label: a.action_type, value: a.logit, bias: actionBiases[i],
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
  canvas: HTMLCanvasElement,
  focusedBrain: BrainState | null,
  activeActionNeuronId: number | null,
  transform: BrainTransform,
  actionBiases: number[] = [],
) {
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);

  if (!focusedBrain) {
    ctx.fillStyle = '#64748b';
    ctx.font = '15px "Outfit Variable"';
    ctx.fillText('No focused organism', 16, 30);
    return;
  }

  const layout = computeBrainLayout(focusedBrain, activeActionNeuronId, actionBiases);
  const { positions } = layout;
  const { scale } = transform;

  ctx.save();
  ctx.translate(transform.x, transform.y);
  ctx.scale(scale, scale);

  const cssScale = scale * canvas.clientWidth / canvas.width;
  const showWeightLabels = cssScale > 1.0;
  const showMetrics = cssScale > 0.62;

  const drawSynapseWeightLabel = (
    pre: { x: number; y: number },
    post: { x: number; y: number },
    weight: number,
    eligibility: number,
  ) => {
    const wLabel = weight.toFixed(2);
    const eLabel = `e=${eligibility.toFixed(2)}`;
    const vx = post.x - pre.x;
    const vy = post.y - pre.y;
    const length = Math.hypot(vx, vy) || 1;
    const nx = -vy / length;
    const ny = vx / length;
    const midX = (pre.x + post.x) / 2 + nx * 7;
    const midY = (pre.y + post.y) / 2 + ny * 7;

    ctx.font = '10px "Outfit Variable"';
    const weightWidth = ctx.measureText(wLabel).width;
    const eligibilityWidth = ctx.measureText(eLabel).width;
    const boxWidth = Math.max(weightWidth, eligibilityWidth) + 4;
    ctx.fillStyle = 'rgba(253, 252, 248, 0.92)';
    ctx.fillRect(midX - boxWidth / 2, midY - 7, boxWidth, 26);

    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = weight >= 0 ? '#075985' : '#b91c1c';
    ctx.fillText(wLabel, midX, midY);
    ctx.fillStyle = '#57534e';
    ctx.fillText(eLabel, midX, midY + 12);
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

  const drawSelfSynapseWeightLabel = (
    node: { x: number; y: number },
    weight: number,
    eligibility: number,
  ) => {
    const labelX = node.x - 50;
    const labelY = node.y - 2;
    const wLabel = weight.toFixed(2);
    const eLabel = `e=${eligibility.toFixed(2)}`;

    ctx.font = '10px "Outfit Variable"';
    const weightWidth = ctx.measureText(wLabel).width;
    const eligibilityWidth = ctx.measureText(eLabel).width;
    const boxWidth = Math.max(weightWidth, eligibilityWidth) + 4;
    ctx.fillStyle = 'rgba(253, 252, 248, 0.92)';
    ctx.fillRect(labelX - boxWidth / 2, labelY - 7, boxWidth, 26);

    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = weight >= 0 ? '#075985' : '#b91c1c';
    ctx.fillText(wLabel, labelX, labelY);
    ctx.fillStyle = '#57534e';
    ctx.fillText(eLabel, labelX, labelY + 12);
    ctx.textAlign = 'start';
    ctx.textBaseline = 'alphabetic';
  };

  // Draw synapses
  ctx.lineWidth = 1;
  for (const neuron of [...focusedBrain.sensory, ...focusedBrain.inter]) {
    const pre = positions.get(neuron.neuron.neuron_id);
    if (!pre) continue;
    for (const synapse of neuron.synapses) {
      const post = positions.get(synapse.post_neuron_id);
      if (!post) continue;
      const strokeColor = synapse.weight >= 0 ? 'rgba(7, 89, 133, 0.55)' : 'rgba(185, 60, 40, 0.55)';
      const strokeWidth = Math.max(1.3, Math.min(5, Math.abs(synapse.weight) * 2.8));
      if (pre.id === post.id) {
        drawSelfSynapse(pre, strokeColor, strokeWidth);
        if (showWeightLabels) drawSelfSynapseWeightLabel(pre, synapse.weight, synapse.eligibility);
      } else {
        drawDirectedSynapse(pre, post, strokeColor, strokeWidth);
        if (showWeightLabels)
          drawSynapseWeightLabel(pre, post, synapse.weight, synapse.eligibility);
      }
    }
  }

  // Draw nodes
  for (const [, node] of positions) {
    ctx.beginPath();
    ctx.fillStyle =
      node.type === 'sensory'
        ? '#f59e0b'
        : node.type === 'inter'
          ? '#2563eb'
          : '#16a34a';
    ctx.arc(node.x, node.y, NODE_RADIUS, 0, Math.PI * 2);
    ctx.fill();
    if (node.isActive) {
      ctx.strokeStyle = '#b45309';
      // Keep highlight visible even when zoomed out.
      ctx.lineWidth = Math.max(2.0, 2.0 / Math.max(scale, 0.05));
      ctx.stroke();
    }

    const isInput = node.type === 'sensory';
    const x = node.x + (isInput ? -17 : 17);
    ctx.textAlign = isInput ? 'right' : 'left';
    if (node.label) {
      ctx.fillStyle = node.isActive ? '#087562' : '#16363c';
      ctx.font = `${node.isActive ? '700' : '500'} 18px "Outfit Variable", sans-serif`;
      ctx.fillText(node.label, x, node.y + 5, isInput ? 165 : 124);
    }
    if (showMetrics) {
      ctx.font = '14px "JetBrains Mono Variable", monospace';
      ctx.fillStyle = '#526970';
      const metricsY = node.y + (node.label ? 23 : 5);
      const valueLabel = node.type === 'action' ? 'logit' : 'h';
      ctx.fillText(`${valueLabel}=${node.value.toFixed(2)}`, x, metricsY);
      if (node.bias != null) ctx.fillText(`b=${node.bias.toFixed(2)}`, x, metricsY + 16);
      if (node.timeConstant != null) ctx.fillText(`τ=${formatTimeConstant(node.timeConstant)}`, x, metricsY + 32);
    }
  }

  ctx.restore();
}
