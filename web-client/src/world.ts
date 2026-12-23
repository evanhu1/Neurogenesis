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

function offset({ width }: WorldSnapshot, from: Position, to: Position): Position {
  const wrap = (d: number) => d - width * Math.round(d / width);
  return [wrap(to[0] - from[0]), to[1] - from[1], wrap(to[2] - from[2])];
}

export function apart(world: WorldSnapshot, a: Position, b: Position) {
  return Math.hypot(...offset(world, a, b));
}

export function inJaws(world: WorldSnapshot, eater: WorldOrganismState): OrganismId | null {
  const [i, j, k, w] = eater.facing;
  const ahead = [1 - 2 * (j * j + k * k), 2 * (i * j + w * k), 2 * (i * k - w * j)];
  const narrow = Math.cos(world.interaction_half_angle_deg * Math.PI / 180);
  let nearest = world.interaction_reach * eater.length, caught: OrganismId | null = null;
  const touch = (at: Position, id: OrganismId | null) => {
    if (Math.abs(at[1] - eater.position[1]) > nearest) return;
    const [x, y, z] = offset(world, eater.position, at), gap = Math.hypot(x, y, z);
    if (!gap || gap > nearest || x * ahead[0] + y * ahead[1] + z * ahead[2] < narrow * gap) return;
    [nearest, caught] = [gap, id];
  };
  for (const { position, id } of world.organisms) touch(position, id);
  for (const { position } of world.foods) touch(position, null);
  return caught;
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
