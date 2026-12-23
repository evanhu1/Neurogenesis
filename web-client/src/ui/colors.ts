import type { RgbColor } from '../types';

export const SERIES = '#d5d1ce';
export const CONTRAST_SERIES = '#d9743f';

export type Tint = readonly [hue: number, saturation: number, lightness: number];

const WHEEL = [0.11, 0.3, 0.48, 0.75, 1.11];

function wheel({ r, g, b }: RgbColor) {
  const high = Math.max(r, g, b), chroma = high - Math.min(r, g, b);
  if (!chroma) return { hue: 0, purity: 0 };
  const sixth = high === r ? ((g - b) / chroma + 6) % 6 : high === g ? (b - r) / chroma + 2 : (r - g) / chroma + 4;
  const turn = (sixth * 4) / 6, corner = Math.floor(turn);
  return { hue: WHEEL[corner] + (turn - corner) * (WHEEL[corner + 1] - WHEEL[corner]), purity: chroma / high };
}

export function planktonTint(scent: RgbColor): Tint {
  const { hue, purity } = wheel(scent);
  return [hue % 1, 0.62 * purity, 0.4];
}

export function animalTint(scent: RgbColor, hunts: boolean): Tint {
  const { hue, purity } = wheel(scent);
  if (hunts) return [(0.97 + 0.07 * Math.sin(2 * Math.PI * hue) * purity) % 1, 0.86, 0.62];
  return [hue % 1, 0.25 + 0.65 * purity, 0.66];
}

export function css([hue, saturation, lightness]: Tint) {
  return `hsl(${360 * hue} ${100 * saturation}% ${100 * lightness}%)`;
}
