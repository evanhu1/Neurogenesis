import type { Cue, Vec3 } from '../types';

export const SERIES = '#d5d1ce';
export const CONTRAST_SERIES = '#d9743f';

const SCENTLESS = 0.2;

export function tone(odor: number) {
  return SCENTLESS + (1 - SCENTLESS) * odor;
}

export function css(scent: Vec3) {
  return `rgb(${scent.map((odor) => Math.round(255 * tone(odor))).join(', ')})`;
}

export const CUE_COLORS: Record<Cue, string> = {
  WantPrey: '#ff6a45',
  WantScent: '#ffe58f',
};
