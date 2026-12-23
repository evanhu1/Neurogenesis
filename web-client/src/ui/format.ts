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

export function clockTime(hour: number): string {
  const minutes = Math.floor((((hour + 0.5) % 1) * 24 * 60) / 10) * 10;
  return `${String(Math.floor(minutes / 60)).padStart(2, '0')}:${String(minutes % 60).padStart(2, '0')}`;
}

export function worldLabel(name: string): { title: string; tag: string } {
  const generated = /^(seed-(\d+)|world)-([0-9a-f]{32})$/.exec(name);
  if (!generated) return { title: name, tag: '' };
  return { title: generated[2] ? 'Seed ' + generated[2] : 'World', tag: generated[3].slice(0, 4) };
}

export function words(name: string): string {
  const spaced = name.replaceAll('_', ' ').replace(/([a-z])([A-Z])/g, '$1 $2').toLowerCase();
  return spaced[0].toUpperCase() + spaced.slice(1);
}

const traitLabels: Record<string, string> = {
  num_neurons: 'Hidden neurons',
  num_synapses: 'Connections',
  diet: 'Diet, 0 plants to 1 flesh',
  body_mass: 'Body mass',
  max_organism_age: 'Maximum age',
  hebb_eta_gain: 'Learning rate',
  eligibility_retention: 'Memory trace',
  recurrent_inputs: 'Recurrent connections',
};

export function traitLabel(name: string): string {
  return traitLabels[name] ?? words(name);
}
