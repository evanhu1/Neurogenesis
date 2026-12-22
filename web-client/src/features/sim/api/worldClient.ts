// Typed client for the file-based sim-server. Every world is addressed by name;
// mutating calls advance the `<name>.bin` file on disk. `openStream` wraps the
// live-animation WebSocket.

import type {
  ApiOrganismGenome,
  ApiOrganismDetail,
  ApiStreamFrame,
  StreamFrame,
  StreamControl,
  ApiWorldResponse,
  ApiWorldSnapshot,
  EcoView,
  FindResult,
  GenomeView,
  LineageView,
  ScorecardView,
  TimeseriesData,
} from '../../../types';
import { apiBase, wsBase } from '../constants';
import { normalizeOrganismDetail, normalizeWorldResponse, normalizeWorldSnapshot, normalizeStreamFrame } from '../../../protocol';

async function request<T>(path: string, method: string, body?: unknown): Promise<T> {
  const response = await fetch(`${apiBase}${path}`, {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  });

  const text = await response.text();
  let parsed: unknown = null;
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = null;
    }
  }

  if (!response.ok) {
    let message: string | null = null;
    const record = parsed && typeof parsed === 'object' ? (parsed as Record<string, unknown>) : null;
    if (record && typeof record.message === 'string') message = record.message;
    if (!message && text.trim()) message = text.trim();
    const error = new Error(message ?? `request failed (${response.status})`) as Error & {
      status?: number;
    };
    error.status = response.status;
    throw error;
  }

  if (parsed !== null) return parsed as T;
  throw new Error('request succeeded but response was not JSON');
}

export type NewWorldParams = {
  name?: string;
  seed?: number;
  config?: string;
  set?: string[];
  scale?: [number, number];
  threads?: number;
  report_every?: number;
  founder_genomes?: ApiOrganismGenome[];
};

export const worldClient = {
  listWorlds: () => request<string[]>('/worlds', 'GET'),
  createWorld: (params: NewWorldParams) => request<ApiWorldResponse>('/worlds', 'POST', params).then(normalizeWorldResponse),
  getSnapshot: (name: string) =>
    request<ApiWorldSnapshot>(`/worlds/${encodeURIComponent(name)}/snapshot`, 'GET').then(normalizeWorldSnapshot),
  step: (name: string, count: number) =>
    request<ApiWorldResponse>(`/worlds/${encodeURIComponent(name)}/step`, 'POST', { count }).then(normalizeWorldResponse),
  runTo: (name: string, turn: number) =>
    request<ApiWorldResponse>(`/worlds/${encodeURIComponent(name)}/run-to`, 'POST', { turn }).then(normalizeWorldResponse),
  getOrganism: (name: string, id: number) =>
    request<ApiOrganismDetail>(
      `/worlds/${encodeURIComponent(name)}/organism/${id}`,
      'GET',
    ).then(normalizeOrganismDetail),

  // --- Research reads (CLI-parity), surfaced in the cockpit panels ----------
  getScorecard: (name: string) =>
    request<ScorecardView>(`/worlds/${encodeURIComponent(name)}/scorecard`, 'GET'),
  getEco: (name: string) => request<EcoView>(`/worlds/${encodeURIComponent(name)}/eco`, 'GET'),
  getLineage: (name: string) =>
    request<LineageView>(`/worlds/${encodeURIComponent(name)}/lineage`, 'GET'),
  getGenome: (name: string) =>
    request<GenomeView>(`/worlds/${encodeURIComponent(name)}/genome?drift=true`, 'GET'),
  getTimeseries: (name: string, cols?: string[], last?: number) => {
    const params = new URLSearchParams();
    if (cols && cols.length > 0) params.set('cols', cols.join(','));
    if (last != null) params.set('last', String(last));
    const query = params.toString();
    return request<TimeseriesData>(
      `/worlds/${encodeURIComponent(name)}/timeseries${query ? `?${query}` : ''}`,
      'GET',
    );
  },
  find: (name: string, expr: string, limit?: number, fields?: string[]) => {
    const params = new URLSearchParams({ expr });
    if (limit != null) params.set('limit', String(limit));
    if (fields && fields.length > 0) params.set('fields', fields.join(','));
    return request<FindResult>(
      `/worlds/${encodeURIComponent(name)}/find?${params.toString()}`,
      'GET',
    );
  },
};

export type StreamHandlers = {
  onOpen: () => void;
  onFrame: (frame: StreamFrame) => void;
  onError: (error: unknown) => void;
  onClose: () => void;
};

export function sendControl(socket: WebSocket | null, control: StreamControl) {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(control));
}

export function openStream(name: string, tps: number, handlers: StreamHandlers): WebSocket {
  const socket = new WebSocket(
    `${wsBase}/worlds/${encodeURIComponent(name)}/stream?tps=${tps}`,
  );
  socket.onopen = handlers.onOpen;
  socket.onmessage = (event) => {
    try {
      handlers.onFrame(normalizeStreamFrame(JSON.parse(event.data) as ApiStreamFrame));
    } catch (err) {
      handlers.onError(err);
      socket.close();
    }
  };
  socket.onclose = handlers.onClose;
  return socket;
}
