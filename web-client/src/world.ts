import { normalizeMetrics } from './protocol';
import type { OrganismId, TickDelta, WorldOrganismState, WorldSnapshot } from './types';

export function applyTickDelta(snapshot: WorldSnapshot, delta: TickDelta): WorldSnapshot {
  if (delta.turn !== snapshot.turn + 1) throw new Error('Missing simulation tick');
  const movements = new Map(delta.moves.map(({ id, to }) => [id, to]));
  const facings = new Map(delta.facing_updates.map(({ id, facing }) => [id, facing]));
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
    organisms.push({
      ...organism,
      ...vitals,
      position: movements.get(organism.id) ?? organism.position,
      facing: facings.get(organism.id) ?? organism.facing,
      age_turns: organism.age_turns + 1,
    });
  }
  for (const child of delta.spawned) organisms.push(child);

  let foods = snapshot.foods;
  if (removedFoods.size || delta.food_spawned.length) {
    foods = foods.filter((food) => !removedFoods.has(food.id));
    for (const food of delta.food_spawned) {
      if (!removedFoods.has(food.id)) foods.push(food);
    }
  }
  return {
    ...snapshot, turn: delta.turn, organisms, foods,
    metrics: normalizeMetrics(delta.metrics, organisms),
  };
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
