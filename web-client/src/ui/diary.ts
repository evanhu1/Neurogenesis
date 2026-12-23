import type { WorldOrganismState, WorldSnapshot } from '../types';
import { apart, findOrganism, inJaws } from '../world';
import { intentOf, isHunter } from './intent';

export type Deed = { says: string; rank: number; times: number; hour: number; first: number; last: number };

const KEPT = 40;
const PAUSE = 12;
const FRESH = 8;
const DASH = 0.85;
const REST = 0.1;
const BURNED = 'Burned in the sun';
const REACH = 4;
const PENNILESS = 8;

function killed(before: WorldSnapshot, after: WorldSnapshot, hunter: WorldOrganismState) {
  return before.organisms.some(({ id, position }) => apart(after, position, hunter.position) < REACH && !findOrganism(after, id));
}

function missed(before: WorldSnapshot, after: WorldSnapshot, hunter: WorldOrganismState) {
  const fed = hunter.prey_consumptions_count !== findOrganism(before, hunter.id)?.prey_consumptions_count;
  return hunter.mouth !== 'Attack' || fed ? null : inJaws(after, hunter);
}

function deeds(before: WorldSnapshot, after: WorldSnapshot, was: WorldOrganismState, is: WorldOrganismState) {
  const fleeing = intentOf(is) === 'flee';
  const flesh = is.prey_consumptions_count - was.prey_consumptions_count;
  const bit = flesh > 0 && is.mouth === 'Attack';
  const dodged = !is.damage_taken_last_turn && after.organisms.some((o) =>
    apart(after, o.position, is.position) <= after.interaction_reach * o.length && missed(before, after, o) === is.id);
  const list: [string, number][] = [
    ['Bred', is.reproductions_count - was.reproductions_count],
    ['Was bitten', Number(is.damage_taken_last_turn > 0)],
    [BURNED, Number(!is.damage_taken_last_turn && is.health < was.health)],
    [bit && killed(before, after, is) ? 'Killed its prey' : bit ? 'Bit its prey' : 'Ate remains', flesh],
    ['Struck and missed', Number(missed(before, after, is) != null)],
    ['Dodged a bite', Number(dodged)],
    ['Dashed from a hunter', Number(fleeing && is.thrust > DASH)],
    ['Edged away from a hunter', Number(fleeing && is.thrust <= DASH)],
    ['Grazed', is.plant_consumptions_count - was.plant_consumptions_count],
    ['Called for a mate', Number(is.calling)],
    ['Rested', Number(is.thrust < REST)],
  ];
  return list.map(([says, times], rank) => ({ says, times, rank })).filter(({ times }) => times > 0);
}

export function watch(diary: Deed[], before: WorldSnapshot, after: WorldSnapshot, id: number): Deed[] {
  const was = findOrganism(before, id), is = findOrganism(after, id);
  if (!was || !is) return diary;
  const { turn, sunlight: { hour } } = after;
  let entries = diary;
  for (const { says, times, rank } of deeds(before, after, was, is).reverse()) {
    const recent = entries.find((deed) => deed.says === says && turn - deed.last <= PAUSE);
    entries = recent
      ? entries.map((deed) => deed === recent ? { ...deed, times: deed.times + times, last: turn } : deed)
      : [{ says, rank, times, hour, first: turn, last: turn }, ...entries].slice(0, KEPT);
  }
  return entries;
}

export function lately(diary: Deed[], turn: number) {
  const fresh = diary.filter((deed) => turn - deed.last < FRESH);
  return fresh.length ? fresh.reduce((best, deed) => deed.rank < best.rank ? deed : best).says : null;
}

export function epitaph(last: WorldOrganismState, lifespan: number, diary: Deed[], turn: number) {
  const { id, energy, age_turns, reproductions_count } = last;
  const burning = diary.some((deed) => deed.says === BURNED && deed.last === turn);
  const fate = energy < PENNILESS ? 'starved' : age_turns + 1 >= lifespan ? 'died of old age' : burning ? 'burned in the sun' : 'was eaten';
  const young = reproductions_count === 1 ? 'one child' : `${reproductions_count || 'no'} children`;
  return `${isHunter(last) ? 'Hunter' : 'Grazer'} ${id} ${fate} at age ${age_turns}. It had ${young}.`;
}
