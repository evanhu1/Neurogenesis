import type {
  ApiNewWorldRequest,
  ApiOrganismDetail,
  ApiRunToRequest,
  ApiStepRequest,
  ApiStreamFrame,
  ApiWorldResponse,
  ApiWorldSnapshot,
  EcoView,
  FindField,
  FindResult,
  GenomeView,
  LineageView,
  ScorecardView,
  SeriesColumn,
  StreamControl,
  StreamFrame,
  TimeseriesData,
} from '../../../types';
import {
  normalizeOrganismDetail,
  normalizeStreamFrame,
  normalizeWorldResponse,
  normalizeWorldSnapshot,
} from '../../../protocol';

const apiBase = import.meta.env.VITE_API_BASE ?? 'http://127.0.0.1:8080';
const wsBase = apiBase.replace(/^http/, 'ws');

export class RequestError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
  }
}

function worldPath(name: string, route: string, params?: Record<string, string | number | undefined>) {
  const path = `/worlds/${encodeURIComponent(name)}/${route}`;
  if (!params) return path;
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value != null) query.set(key, String(value));
  }
  return query.size ? `${path}?${query}` : path;
}

async function request<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(apiBase + path, {
    method: body === undefined ? 'GET' : 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }).catch(() => {
    throw new Error(`Cannot reach the simulation server at ${apiBase}. Start sim-server, then try again.`);
  });
  const text = await response.text();
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    parsed = null;
  }
  if (!response.ok) {
    const message = parsed && typeof parsed === 'object' &&
      'message' in parsed && typeof parsed.message === 'string' ? parsed.message : '';
    throw new RequestError(response.status, message || text.trim() || `request failed (${response.status})`);
  }
  if (parsed === null) throw new Error('request succeeded but response was not JSON');
  return parsed as T;
}

export const worldClient = {
  listWorlds: () => request<string[]>('/worlds'),
  createWorld: (params: ApiNewWorldRequest) =>
    request<ApiWorldResponse>('/worlds', params).then(normalizeWorldResponse),
  getSnapshot: (name: string) =>
    request<ApiWorldSnapshot>(worldPath(name, 'snapshot')).then(normalizeWorldSnapshot),
  step: (name: string, count: number) =>
    request<ApiWorldResponse>(worldPath(name, 'step'), { count } satisfies ApiStepRequest)
      .then(normalizeWorldResponse),
  runTo: (name: string, turn: number) =>
    request<ApiWorldResponse>(worldPath(name, 'run-to'), { turn } satisfies ApiRunToRequest)
      .then(normalizeWorldResponse),
  getOrganism: (name: string, id: number) =>
    request<ApiOrganismDetail>(worldPath(name, `organism/${id}`)).then(normalizeOrganismDetail),
  getScorecard: (name: string) => request<ScorecardView>(worldPath(name, 'scorecard')),
  getEco: (name: string) => request<EcoView>(worldPath(name, 'eco')),
  getLineage: (name: string) => request<LineageView>(worldPath(name, 'lineage')),
  getGenome: (name: string) => request<GenomeView>(worldPath(name, 'genome', { drift: 'true' })),
  getTimeseries: (name: string, cols?: readonly SeriesColumn[], last?: number) =>
    request<TimeseriesData>(worldPath(name, 'timeseries', {
      cols: cols?.length ? cols.join(',') : undefined,
      last,
    })),
  find: (name: string, expr: string, limit?: number, fields?: readonly FindField[]) =>
    request<FindResult>(worldPath(name, 'find', {
      expr,
      limit,
      fields: fields?.length ? fields.join(',') : undefined,
    })),
};

type StreamHandlers = {
  onOpen: () => void;
  onFrame: (frame: StreamFrame) => void;
  onError: (error: unknown) => void;
  onClose: () => void;
};

export type WorldStream = {
  send: (control: StreamControl) => void;
  close: () => void;
};

export function openStream(name: string, tps: number, handlers: StreamHandlers): WorldStream {
  const socket = new WebSocket(wsBase + worldPath(name, 'stream', { tps }));
  socket.onopen = handlers.onOpen;
  socket.onclose = handlers.onClose;
  socket.onmessage = (event) => {
    try {
      handlers.onFrame(normalizeStreamFrame(JSON.parse(event.data) as ApiStreamFrame));
    } catch (err) {
      handlers.onError(err);
      socket.close();
    }
  };
  return {
    send(control) {
      if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(control));
    },
    close: () => socket.close(),
  };
}
