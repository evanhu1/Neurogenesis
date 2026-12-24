import type { WorldOrganismState, WorldSnapshot } from '../types';
import { apart, findOrganism } from '../world';
import { INTENTS, intentOf, nameOf, wound } from './intent';

export type Deed = { says: string; rank: number; turns: number; first: number; last: number };

const KEPT = 40;
const PAUSE = 12;
const FRESH = 8;
const NIBBLE = 0.02;
const NEARLY = 0.9;
const WHOLE = 0.995;

function deeds(was: WorldOrganismState, is: WorldOrganismState, ripe: number) {
  const intent = intentOf(is);
  const list: [string, boolean][] = [
    ['Dividing in two', is.reproductions_count > was.reproductions_count],
    ['Being bitten', wound(is) > NIBBLE],
    ['Biting its prey', is.prey > was.prey],
    ['Eating remains', is.remains > was.remains],
    ['Eating plankton', is.plankton > was.plankton],
    ['About to divide', is.energy > NEARLY * ripe],
    [INTENTS[intent].label, intent !== 'roam'],
  ];
  return list.map(([says, happened], rank) => ({ says, happened, rank })).filter(({ happened }) => happened);
}

export function watch(diary: Deed[], before: WorldSnapshot, after: WorldSnapshot, id: number, ripe = Infinity): Deed[] {
  const was = findOrganism(before, id), is = findOrganism(after, id);
  if (!was || !is) return diary;
  const { turn } = after;
  let entries = diary;
  for (const { says, rank } of deeds(was, is, ripe).reverse()) {
    const recent = entries.find((deed) => deed.says === says && turn - deed.last <= PAUSE);
    entries = recent
      ? entries.map((deed) => deed === recent ? { ...deed, turns: deed.turns + 1, last: turn } : deed)
      : [{ says, rank, turns: 1, first: turn, last: turn }, ...entries].slice(0, KEPT);
  }
  return entries;
}

export function lately(diary: Deed[], turn: number) {
  const fresh = diary.filter((deed) => turn - deed.last < FRESH);
  return fresh.length ? fresh.reduce((best, deed) => deed.rank < best.rank ? deed : best).says : null;
}

export function epitaph(last: WorldOrganismState, after: WorldSnapshot) {
  const { position, energy, age_turns, reproductions_count } = last;
  const remains = after.foods.find((food) => food.kind === 'Remains' && apart(after, food.position, position) < 0.01);
  const fate = remains && remains.energy > WHOLE * energy ? 'starved' : 'was eaten';
  const young = reproductions_count === 1 ? 'one child' : `${reproductions_count || 'no'} children`;
  return `${nameOf(last)} ${fate} at age ${age_turns}. It had ${young}.`;
}
