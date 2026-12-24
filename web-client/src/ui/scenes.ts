import type { WorldSnapshot } from '../types';
import { apart, crowd } from '../world';
import { int, num, percent } from './format';
import { harm, intentOf, livingOf } from './intent';

export type Scene = { star: number; says: string };

const CLOSE = 3;
const PLACE = 4;
const CROWD = 5;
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
  return organisms.filter((o) => livingOf(o) === 'Hunter' && intentOf(o) === 'chase');
}

function chase(world: WorldSnapshot): Scene | undefined {
  const near = hunters(world);
  const shy = world.organisms.filter((o) => intentOf(o) === 'flee').sort((a, b) => a.pull - b.pull).slice(0, SHYEST);
  const chases = shy.map((prey) => {
    const gaps = near.filter((hunter) => hunter !== prey).map((hunter) => apart(world, hunter.position, prey.position));
    return { prey, gap: Math.min(...gaps) };
  });
  const best = top(chases, ({ gap }) => Math.max(0, CLOSE - gap));
  return best && { star: best.prey.id, says: `It is fleeing, with a hunter ${best.gap.toFixed(1)} away.` };
}

function hunt(world: WorldSnapshot): Scene | undefined {
  const best = top(hunters(world), (o) => o.prey / (100 + o.age_turns));
  return best && {
    star: best.id,
    says: `A hunter at work. It has taken ${num(best.prey)} energy from prey in ${int(best.age_turns)} turns.`,
  };
}

function victim({ organisms }: WorldSnapshot): Scene | undefined {
  const best = top(organisms, harm);
  return best && { star: best.id, says: `It has just lost ${percent(harm(best))} of its energy to bites.` };
}

function swarm({ organisms }: WorldSnapshot): Scene | undefined {
  const near = crowd(organisms, PLACE), star = near[near.length >> 1];
  return near.length < CROWD ? undefined : { star: star.id, says: `One of ${int(near.length)} animals crowded into one small place.` };
}

function birth({ organisms }: WorldSnapshot): Scene | undefined {
  const best = top(organisms, (o) => o.generation && YOUNG - o.age_turns);
  return best && { star: best.id, says: 'A newborn. Its parent has just split in two.' };
}

function elder({ organisms }: WorldSnapshot): Scene | undefined {
  const best = top(organisms, (o) => o.age_turns);
  return best && { star: best.id, says: `The oldest animal alive, at ${int(best.age_turns)} turns.` };
}

export const SCENES = [chase, hunt, victim, swarm, birth, elder];
