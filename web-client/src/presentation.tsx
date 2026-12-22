export function formatFloat(value: number | null | undefined, digits = 3): string {
  return value == null || !Number.isFinite(value) ? 'n/a' : value.toFixed(digits);
}

export function formatInteger(value: number | null | undefined): string {
  return value == null || !Number.isFinite(value) ? 'n/a' : Math.round(value).toLocaleString();
}

export function formatPercent(ratio: number, digits = 1): string {
  return Number.isFinite(ratio) ? `${(ratio * 100).toFixed(digits)}%` : 'n/a';
}

export function SectionLabel({ children }: { children: React.ReactNode }) {
  return (
    <h3 className="text-[11px] font-semibold uppercase tracking-[0.18em] text-ink/60">{children}</h3>
  );
}
