export function int(value: number | null | undefined): string {
  return value == null || !Number.isFinite(value) ? '–' : Math.round(value).toLocaleString();
}

export function num(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return '–';
  const size = Math.abs(value);
  if (size >= 1000 || Number.isInteger(value)) return int(value);
  if (size >= 100) return value.toFixed(0);
  if (size >= 10) return value.toFixed(1);
  if (size >= 0.1) return value.toFixed(2);
  return size < 1e-6 ? '0' : String(Number(value.toPrecision(2)));
}

export function percent(fraction: number | null | undefined): string {
  if (fraction == null || !Number.isFinite(fraction)) return '–';
  if (fraction > 0 && fraction < 0.01) return '<1%';
  return Math.round(fraction * 100) + '%';
}

export function worldLabel(name: string): { title: string; tag: string } {
  const generated = /^(seed-(\d+)|world)-([0-9a-f]{32})$/.exec(name);
  if (!generated) return { title: name, tag: '' };
  return { title: generated[2] ? 'Seed ' + generated[2] : 'World', tag: generated[3].slice(0, 4) };
}

export function words(name: string): string {
  const spaced = name.replace(/([a-z])([A-Z\d])/g, '$1 $2').toLowerCase();
  return spaced[0].toUpperCase() + spaced.slice(1);
}

export const TRAITS: Record<string, string> = {
  cannibal: 'Taste for its own skin',
  skin_red: 'Red in its skin',
  skin_green: 'Green in its skin',
  skin_blue: 'Blue in its skin',
  mouth_red: 'Red its mouth wants',
  mouth_green: 'Green its mouth wants',
  mouth_blue: 'Blue its mouth wants',
  nose_red: 'Red its nose knows',
  nose_green: 'Green its nose knows',
  nose_blue: 'Blue its nose knows',
  links: 'Connections',
};
