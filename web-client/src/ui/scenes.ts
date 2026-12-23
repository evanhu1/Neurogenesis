import type { WorldOrganismState, WorldSnapshot } from '../types';
import { apart } from '../world';
import { int } from './format';
import { byIntent, intentOf, isHunter } from './intent';

export type Scene = { star: number; says: string };

const CLOSE = 5;
const PREY = 3;
const PLACE = 6;
const COLONY = 6;

function top<T>(items: Iterable<T>, score: (item: T) => number) {
  let best: T | undefined, record = 0;
  for (const item of items) {
    const points = score(item);
    if (points > record) [best, record] = [item, points];
  }
  return best;
}

function chase(world: WorldSnapshot): Scene | undefined {
  const hunters = world.organisms.filter((o) => isHunter(o) && intentOf(o) === 'hunt');
  const menace = (prey: WorldOrganismState) => (hunter: WorldOrganismState) => {
    const gap = hunter.length > prey.length ? apart(world, hunter.position, prey.position) : Infinity;
    return gap < CLOSE ? hunter.length / prey.length / (1 + gap) : 0;
  };
  const chases = world.organisms.filter((o) => intentOf(o) === 'flee').flatMap((prey) => {
    const hunter = top(hunters, menace(prey));
    return hunter ? [{ prey, hunter }] : [];
  });
  const best = top(chases, ({ prey, hunter }) => menace(prey)(hunter));
  return best && {
    star: best.prey.id,
    says: `A hunter ${Number((best.hunter.length / best.prey.length).toFixed(1))} times its length is closing in.`,
  };
}

function hunt(world: WorldSnapshot): Scene | undefined {
  const skill = (o: WorldOrganismState) => o.prey_consumptions_count / (100 + o.age_turns);
  const surrounded = (hunter: WorldOrganismState) => world.organisms.filter((o) =>
    !isHunter(o) && o.length < hunter.length && apart(world, o.position, hunter.position) < CLOSE).length >= PREY;
  const best = world.organisms.filter((o) => isHunter(o) && intentOf(o) === 'hunt')
    .sort((a, b) => skill(b) - skill(a)).find(surrounded);
  return best && {
    star: best.id,
    says: `A hunter at work. It has taken ${int(best.prey_consumptions_count)} bites of flesh in ${int(best.age_turns)} turns.`,
  };
}

function courtship({ organisms }: WorldSnapshot): Scene | undefined {
  const best = top(organisms, (o) => o.calling && intentOf(o) === 'court' ? o.pull * (0.2 + o.thrust) : 0);
  return best && { star: best.id, says: 'It is calling for a mate, and swimming toward an answer.' };
}

function swarm({ organisms }: WorldSnapshot): Scene | undefined {
  const places = new Map<string, WorldOrganismState[]>();
  for (const o of organisms) {
    if (isHunter(o)) continue;
    const key = o.position.map((v) => Math.floor(v / PLACE)).join();
    const crowd = places.get(key);
    if (crowd) crowd.push(o);
    else places.set(key, [o]);
  }
  const crowd = top(places.values(), ({ length }) => length);
  const star = crowd?.[crowd.length >> 1];
  return star && { star: star.id, says: `One of ${int(crowd.length)} feeding side by side. A crowd confuses hunters.` };
}

function colony(world: WorldSnapshot): Scene | undefined {
  const near = (o: WorldOrganismState) => Math.min(...world.vents.map((vent) => apart(world, vent, o.position)));
  const best = top(world.organisms, (o) => isHunter(o) ? 0 : COLONY - near(o));
  return best && { star: best.id, says: 'It lives in the dark, on the bacteria that grow around a vent.' };
}

function light({ organisms }: WorldSnapshot): Scene | undefined {
  const best = byIntent(organisms).get('light')?.best;
  return best && { star: best.id, says: `It is swimming ${best.pull > 0 ? 'toward' : 'away from'} the light.` };
}

function elder({ organisms }: WorldSnapshot): Scene | undefined {
  const best = top(organisms, (o) => o.age_turns);
  return best && { star: best.id, says: 'The oldest animal alive.' };
}

export const SCENES = [chase, hunt, courtship, swarm, colony, light, elder];
