import type { OrganismId, Position, TickDelta, WorldOrganismState, WorldSnapshot } from './types';

export function applyTickDelta(snapshot: WorldSnapshot, delta: TickDelta): WorldSnapshot {
  if (delta.turn !== snapshot.turn + 1) throw new Error('Missing simulation tick');
  const organisms: WorldOrganismState[] = [];
  for (const organism of snapshot.organisms) {
    const vitals = delta.vitals[organisms.length];
    if (vitals?.id === organism.id) organisms.push({ ...organism, ...vitals, age_turns: organism.age_turns + 1 });
  }
  for (const child of delta.spawned) organisms.push(child);
  if (organisms.length !== delta.vitals.length) throw new Error('Mismatched organisms');

  const eaten = new Set(delta.food_removed);
  const foods = [...snapshot.foods, ...delta.food_spawned].filter((food) => !eaten.has(food.id));
  if (foods.length !== delta.food_energies.length) throw new Error('Mismatched food');
  foods.forEach((food, index) => {
    const energy = delta.food_energies[index];
    if (energy !== food.energy) foods[index] = { ...food, energy };
  });
  return { ...snapshot, turn: delta.turn, organisms, foods };
}

export function lengthOf(energy: number) {
  return 0.15 * Math.cbrt(energy);
}

export function apart({ width }: WorldSnapshot, a: Position, b: Position) {
  const wrap = (d: number) => d - width * Math.round(d / width);
  return Math.hypot(wrap(a[0] - b[0]), wrap(a[1] - b[1]), wrap(a[2] - b[2]));
}

export function crowd(organisms: WorldOrganismState[], size: number) {
  const places = new Map<string, WorldOrganismState[]>();
  let largest: WorldOrganismState[] = [];
  for (const o of organisms) {
    const key = o.position.map((v) => Math.floor(v / size)).join();
    const place = places.get(key) ?? [];
    places.set(key, place);
    if (place.push(o) > largest.length) largest = place;
  }
  return largest;
}

export function findOrganism(snapshot: WorldSnapshot | null, organismId: OrganismId | null) {
  if (!snapshot || organismId == null) return null;
  const organisms = snapshot.organisms;
  let lo = 0, hi = organisms.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (organisms[mid].id < organismId) lo = mid + 1;
    else hi = mid;
  }
  return organisms[lo]?.id === organismId ? organisms[lo] : null;
}
