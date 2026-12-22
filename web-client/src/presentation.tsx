import type { SpeciesId } from './types';

export function formatFloat(value: number | null | undefined, digits = 3): string {
  return value == null || !Number.isFinite(value) ? 'n/a' : value.toFixed(digits);
}

export function formatInteger(value: number | null | undefined): string {
  return value == null || !Number.isFinite(value) ? 'n/a' : Math.round(value).toLocaleString();
}

export function formatPercent(ratio: number, digits = 1): string {
  return Number.isFinite(ratio) ? `${(ratio * 100).toFixed(digits)}%` : 'n/a';
}

export function colorForSpeciesId(id: SpeciesId): string {
  const digits = String(id);
  let hash = 2166136261;
  for (let i = 0; i < digits.length; i++) {
    hash = Math.imul(hash ^ digits.charCodeAt(i), 16777619);
  }
  const hue = (hash >>> 0) % 360;
  const saturation = 68 + ((hash >>> 9) % 22);
  const lightness = 50 + ((hash >>> 17) % 14);
  return `hsl(${hue}, ${saturation}%, ${lightness}%)`;
}

export function SectionLabel({ children }: { children: React.ReactNode }) {
  return (
    <h3 className="text-[11px] font-semibold uppercase tracking-[0.18em] text-ink/60">{children}</h3>
  );
}
