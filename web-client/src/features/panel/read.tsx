export type ReadProps = { worldName: string | null; revision: number; active: boolean };

export function ReadStatus({ error }: { error?: string | null }) {
  return error ? <p className="text-alarm [overflow-wrap:anywhere]">{error}</p> : <p className="text-mist">Reading the world file…</p>;
}
