import type { LiveMetricsData } from '../../types';

type Props = {
  liveMetrics: LiveMetricsData | null;
  isRunning: boolean;
};

export function SessionOverviewPanel({ liveMetrics, isRunning }: Props) {
  const stats = [
    ['Turn', liveMetrics?.turn],
    ['Organisms', liveMetrics?.metrics.organisms],
    ['Lineages', liveMetrics && Object.keys(liveMetrics.metrics.species_counts).length],
  ] as const;
  return (
    <header>
      <div className="flex items-center justify-between gap-2">
        <h1 className="flex items-center gap-2 text-[19px] font-semibold tracking-tight text-ink">
          <svg aria-hidden viewBox="0 0 32 32" className="h-8 w-8 shrink-0">
            <rect x="0" y="0" width="32" height="32" rx="10" fill="#096f60" />
            <path d="M8 19 14 9 24 13 18 23 8 19 24 13M14 9l4 14" fill="none" stroke="#93e5ce" strokeWidth="1.3" />
            <circle cx="8" cy="19" r="3" fill="#f7f5dc" />
            <circle cx="14" cy="9" r="2.4" fill="#b8f0d9" />
            <circle cx="24" cy="13" r="2.4" fill="#b8f0d9" />
            <circle cx="18" cy="23" r="3" fill="#f7f5dc" />
          </svg>
          <span>Neuro<span className="text-accent">Genesis</span></span>
        </h1>
        <div className="flex items-center gap-1.5 text-xs font-medium text-ink/70">
          <span className={`h-1.5 w-1.5 rounded-full ${isRunning ? 'animate-pulse bg-emerald-500' : 'bg-ink/40'}`} />
          {isRunning ? 'Live' : 'Paused'}
        </div>
      </div>
      <dl className="mt-4 grid grid-cols-3 gap-1 border-y border-line py-3">
        {stats.map(([label, value]) => (
          <div key={label} className="min-w-0">
            <dt className="text-[11px] font-medium text-ink/65">{label}</dt>
            <dd title={value?.toLocaleString()} className="truncate font-mono text-[16px] font-semibold tracking-tight">
              {value?.toLocaleString() ?? '—'}
            </dd>
          </div>
        ))}
      </dl>
    </header>
  );
}
