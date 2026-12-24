import type { Cue, RgbColor } from '../types';

export const SERIES = '#d5d1ce';
export const CONTRAST_SERIES = '#d9743f';

const THIRD = (2 * Math.PI) / 3;

export function hue(angle: number): RgbColor {
  const shine = (third: number) => 0.5 + 0.5 * Math.cos(angle - third * THIRD);
  return { r: shine(0), g: shine(1), b: shine(2) };
}

export function css({ r, g, b }: RgbColor) {
  return `rgb(${[r, g, b].map((v) => Math.round(255 * v)).join(', ')})`;
}

export const CUE_COLORS: Record<Cue, string> = {
  WantRed: css(hue(0)),
  WantGreen: css(hue(THIRD)),
  WantBlue: css(hue(2 * THIRD)),
  WantNear: '#f5e0a6',
};
