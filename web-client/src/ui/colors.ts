const palette = ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263'];

export const SERIES = '#d5d1ce';
export const CONTRAST_SERIES = '#d9743f';
export const OTHER_LINEAGES = '#5b565f';

export function lineageColor(slot: number | undefined): string {
  return slot === undefined ? OTHER_LINEAGES : palette[slot];
}
