import type { WorldOrganismState, WorldSnapshot } from '../types';
import { apart, crowd } from '../world';
import { int, percent } from './format';
import { byIntent, intentOf, livingOf, wound } from './intent';

export type Scene = { star: number; says: string };

const CLOSE = 5;
const PLACE = 6;
const YOUNG = 10;
const SHYEST = 50;

function top<T>(items: Iterable<T>, score: (item: T) => number) {
  let best: T | undefined, record = 0;
  for (const item of items) {
    const points = score(item);
    if (points > record) [best, record] = [item, points];
  }
  return best;
}

function hunters({ organisms }: WorldSnapshot) {
  return organisms.filter((o) => livingOf(o) === 'Hunter' && intentOf(o) === 'approach');
}

function chase(world: WorldSnapshot): Scene | undefined {
  const near = hunters(world);
  const longer = (hunter: WorldOrganismState, prey: WorldOrganismState) => Math.cbrt(hunter.energy / prey.energy);
  const menace = (prey: WorldOrganismState) => (hunter: WorldOrganismState) => {
    const gap = hunter.energy > prey.energy ? apart(world, hunter.position, prey.position) : Infinity;
    return gap < CLOSE ? longer(hunter, prey) / (1 + gap) : 0;
  };
  const shy = world.organisms.filter((o) => intentOf(o) === 'shun').sort((a, b) => a.pull - b.pull).slice(0, SHYEST);
  const chases = shy.flatMap((prey) => {
    const hunter = top(near, menace(prey));
    return hunter ? [{ prey, hunter }] : [];
  });
  const best = top(chases, ({ prey, hunter }) => menace(prey)(hunter));
  return best && {
    star: best.prey.id,
    says: `A hunter ${longer(best.hunter, best.prey).toFixed(1)} times its length is closing in.`,
  };
}

function hunt(world: WorldSnapshot): Scene | undefined {
  const best = top(hunters(world), (o) => o.prey / (100 + o.age_turns));
  return best && {
    star: best.id,
    says: `A hunter at work. It has bitten prey ${int(best.prey)} times in ${int(best.age_turns)} turns.`,
  };
}

function victim({ organisms }: WorldSnapshot): Scene | undefined {
  const best = top(organisms, wound);
  return best && { star: best.id, says: `A bite has just cost it ${percent(wound(best))} of its energy.` };
}

function swarm({ organisms }: WorldSnapshot): Scene | undefined {
  const near = crowd(organisms, PLACE), star = near[near.length >> 1];
  return star && { star: star.id, says: `One of ${int(near.length)} animals crowded into one small place.` };
}

function trail({ organisms }: WorldSnapshot): Scene | undefined {
  const best = byIntent(organisms).get('follow')?.best;
  return best && { star: best.id, says: `It steers by smell, toward ${best.lure?.replace('Want', '').toLowerCase()}.` };
}

function birth({ organisms }: WorldSnapshot): Scene | undefined {
  const best = top(organisms, (o) => o.generation && YOUNG - o.age_turns);
  return best && { star: best.id, says: 'A newborn. Its parent has just split in two.' };
}

function giant({ organisms }: WorldSnapshot): Scene | undefined {
  const best = top(organisms, (o) => o.energy);
  return best && { star: best.id, says: `The largest animal alive, with ${int(best.energy)} energy.` };
}

function elder({ organisms }: WorldSnapshot): Scene | undefined {
  const best = top(organisms, (o) => o.age_turns);
  return best && { star: best.id, says: `The oldest animal alive, at ${int(best.age_turns)} turns.` };
}

export const SCENES = [chase, hunt, victim, swarm, trail, birth, giant, elder];
