import type { OrganismId, Position, TickDelta, WorldOrganismState, WorldSnapshot } from './types';

export function applyTickDelta(snapshot: WorldSnapshot, delta: TickDelta): WorldSnapshot {
  if (delta.turn !== snapshot.turn + 1) throw new Error('Missing simulation tick');
  const removedOrganisms = new Set<OrganismId>();
  const removedFoods = new Set<number>();
  for (const { entity_id } of delta.removed_positions) {
    (entity_id.entity_type === 'Organism' ? removedOrganisms : removedFoods).add(entity_id.id);
  }
  const organisms: WorldOrganismState[] = [];
  for (const organism of snapshot.organisms) {
    if (removedOrganisms.has(organism.id)) continue;
    const vitals = delta.vitals[organisms.length];
    if (vitals?.id !== organism.id) throw new Error('Mismatched live organism');
    organisms.push({ ...organism, ...vitals, age_turns: organism.age_turns + 1 });
  }
  for (const child of delta.spawned) organisms.push(child);

  const drifts = new Map(delta.food_drifts.map(({ id, to }) => [id, to]));
  const foods = [...snapshot.foods, ...delta.food_spawned].filter((food) => !removedFoods.has(food.id));
  if (foods.length !== delta.food_energies.length) throw new Error('Mismatched food');
  foods.forEach((food, index) => {
    const energy = delta.food_energies[index];
    const position = drifts.get(food.id) ?? food.position;
    if (energy !== food.energy || position !== food.position) foods[index] = { ...food, energy, position };
  });
  const { turn, sunlight, metrics } = delta;
  return { ...snapshot, turn, organisms, foods, sunlight, metrics };
}

export function apart({ width }: WorldSnapshot, a: Position, b: Position) {
  const wrap = (d: number) => d - width * Math.round(d / width);
  return Math.hypot(wrap(a[0] - b[0]), a[1] - b[1], wrap(a[2] - b[2]));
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
