import { useEffect, useRef, useState, type ComponentProps, type ReactNode } from 'react';
import type { Vec3 } from '../types';
import { css } from './colors';

const kinds = {
  primary: 'bg-lamp font-semibold text-hull hover:bg-[#fff0c4]',
  quiet: 'bg-ledge text-foam hover:bg-rim',
  bare: 'text-mist hover:bg-ledge hover:text-foam',
};

export function Button({ kind = 'quiet', className = '', ...rest }: ComponentProps<'button'> & {
  kind?: keyof typeof kinds;
}) {
  return (
    <button type="button" {...rest}
      className={`inline-flex h-8 shrink-0 items-center justify-center gap-2 whitespace-nowrap rounded-md px-3 transition-colors disabled:pointer-events-none disabled:opacity-40 ${kinds[kind]} ${className}`} />
  );
}

export const inputClass =
  'h-8 min-w-0 rounded-md bg-ledge px-2.5 text-foam placeholder:text-mist/70 disabled:opacity-40';

export function CloseIcon() {
  return (
    <svg aria-hidden viewBox="0 0 16 16" className="h-3.5 w-3.5" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round">
      <path d="m3 3 10 10M13 3 3 13" />
    </svg>
  );
}

export function Chevron() {
  return (
    <svg aria-hidden viewBox="0 0 12 12" className="h-3 w-3" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d="m2.5 4.5 3.5 3.5 3.5-3.5" />
    </svg>
  );
}

export function Popover({ trigger, label, align = 'left', className = '', children }: {
  trigger: ReactNode;
  label?: string;
  align?: 'left' | 'right';
  className?: string;
  children: (close: () => void) => ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!open) return;
    const outside = (e: PointerEvent) => {
      if (!root.current?.contains(e.target as Node)) setOpen(false);
    };
    const escape = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      e.stopImmediatePropagation();
      setOpen(false);
      button.current?.focus();
    };
    window.addEventListener('pointerdown', outside, true);
    window.addEventListener('keydown', escape, true);
    return () => {
      window.removeEventListener('pointerdown', outside, true);
      window.removeEventListener('keydown', escape, true);
    };
  }, [open]);
  return (
    <div ref={root} className="relative">
      <button ref={button} type="button" aria-expanded={open} aria-label={label} onClick={() => setOpen(!open)}
        className="flex h-9 items-center gap-2 rounded-md bg-hull/80 px-3 text-foam backdrop-blur-sm transition-colors hover:bg-ledge aria-expanded:bg-ledge">
        {trigger}
      </button>
      {open && (
        <div className={`absolute top-11 z-20 rounded-lg bg-hull shadow-[0_16px_48px_rgba(8,7,10,0.55)] ring-1 ring-rim/60 ${align === 'left' ? 'left-0' : 'right-0'} ${className}`}>
          {children(() => setOpen(false))}
        </div>
      )}
    </div>
  );
}

export function Section({ title, aside, children }: { title: string; aside?: ReactNode; children: ReactNode }) {
  return (
    <section>
      <div className="mb-2.5 flex items-baseline justify-between gap-3">
        <h3 className="text-base font-semibold">{title}</h3>
        {aside && <div className="text-xs text-mist">{aside}</div>}
      </div>
      {children}
    </section>
  );
}

export function Facts({ rows }: { rows: [label: string, value: ReactNode][] }) {
  return (
    <dl className="space-y-1.5">
      {rows.map(([label, value]) => (
        <div key={label} className="flex items-baseline justify-between gap-4">
          <dt className="text-mist">{label}</dt>
          <dd className="text-right tabular-nums">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

export function Bar({ value, signed = false, color }: { value: number; signed?: boolean; color?: string }) {
  const size = Math.min(1, Math.abs(value)) * (signed ? 50 : 100);
  const left = signed ? 50 - (value < 0 ? size : 0) : 0;
  return (
    <span className="relative block h-1.5 bg-ledge">
      {signed && <span className="absolute -inset-y-0.5 left-1/2 w-px bg-mist" />}
      <span className={`absolute h-full ${value < 0 ? 'bg-ember' : 'bg-foam'}`}
        style={{ left: `${left}%`, width: `${size}%`, background: color }} />
    </span>
  );
}

export function Swatch({ skin, mouth }: { skin: Vec3; mouth: Vec3 }) {
  return (
    <span title="Its scent, ringed by the scent it eats best" className="h-4 w-4 shrink-0 rounded-full border-4"
      style={{ background: css(skin), borderColor: css(mouth) }} />
  );
}
