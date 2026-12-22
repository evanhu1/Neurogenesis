import type { ReadState } from '../sim/hooks/useRead';

export function fmt(value: number | null | undefined, digits = 3): string {
  return value == null || !Number.isFinite(value) ? 'n/a' : value.toFixed(digits);
}

export function fmtInt(value: number | null | undefined): string {
  return value == null || !Number.isFinite(value) ? 'n/a' : Math.round(value).toLocaleString();
}

export function SectionLabel({ children }: { children: React.ReactNode }) {
  return (
    <h3 className="text-[11px] font-semibold uppercase tracking-[0.18em] text-ink/60">{children}</h3>
  );
}

export function Sparkline({
  values,
  className = 'text-ink/70',
  height = 30,
  highlightFrom,
}: {
  values: (number | null)[];
  className?: string;
  height?: number;
  highlightFrom?: number;
}) {
  const width = 120;
  const finite = values.filter((v): v is number => v != null && Number.isFinite(v));
  if (finite.length === 0) {
    return <div className="text-[11px] text-ink/50">no data</div>;
  }
  const min = Math.min(...finite);
  const max = Math.max(...finite);
  const span = max - min || 1;
  const n = values.length;
  const x = (i: number) => (n <= 1 ? 0 : (i / (n - 1)) * width);
  const y = (v: number) => height - 2 - ((v - min) / span) * (height - 4);

  let d = '';
  let penDown = false;
  values.forEach((v, i) => {
    if (v == null || !Number.isFinite(v)) {
      penDown = false;
      return;
    }
    d += `${penDown ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)} `;
    penDown = true;
  });

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      className={`h-[30px] w-full ${className}`}
      aria-hidden="true"
    >
      {highlightFrom != null && highlightFrom < 1 && (
        <rect
          x={(highlightFrom * width).toFixed(1)}
          y={0}
          width={((1 - highlightFrom) * width).toFixed(1)}
          height={height}
          className="fill-accent/10"
        />
      )}
      <path d={d.trim()} fill="none" stroke="currentColor" strokeWidth={1.2} vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

export function Bar({ frac, className = 'bg-accent/50' }: { frac: number; className?: string }) {
  const clamped = Math.max(0, Math.min(1, frac));
  return (
    <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-muted/40">
      <div className={`h-full rounded-full ${className}`} style={{ width: `${clamped * 100}%` }} />
    </div>
  );
}

export type TabProps = {
  worldName: string | null;
  revision: number;
};

export function TabFrame({
  state,
  children,
}: {
  state: ReadState<unknown>;
  children?: React.ReactNode;
}) {
  if (state.error) {
    return <p className="p-4 text-[11px] text-[#a4492e]">{state.error}</p>;
  }
  if (state.data == null) {
    return (
      <p className="p-4 text-[11px] text-ink/60">{state.loading ? 'Loading…' : 'No data yet.'}</p>
    );
  }
  return <div className="space-y-4 p-3.5">{children}</div>;
}

export function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-baseline justify-between gap-2">
      <span className="text-ink/65">{label}</span>
      <span className="font-mono text-ink/75">{value}</span>
    </div>
  );
}
