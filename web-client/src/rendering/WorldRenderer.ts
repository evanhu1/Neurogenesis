import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  MOTORS, SIGNALS, type OrganismId, type OrganismState, type Position, type WorldOrganismState, type WorldSnapshot,
} from '../types';
import { INTENTS, SIGNAL_COLORS, intentOf, isHunter, type Intent } from '../ui/intent';
import { findOrganism } from '../world';
import { arrow, Batch, calls, grazer, hunter, plankton, remains, skin } from './creatures';
import { Trails } from './trails';
import { Vents } from './vents';
import { Water, water } from './water';

export const DEFAULT_VISIBILITY = Object.freeze({
  organisms: true,
  food: true,
  trails: true,
  pulls: true,
});

export type RenderVisibility = Readonly<Record<keyof typeof DEFAULT_VISIBILITY, boolean>>;

type WorldRendererOptions = {
  onPick: (id: OrganismId | null) => void;
  onHover: (id: OrganismId | null) => void;
  onOverviewChange: (overview: boolean) => void;
};

const TAU = Math.PI * 2;
const PALE = new THREE.Color(0xf6f4f1);
const WOUNDED = new THREE.Color(0xffd0c0);
const BLOOD = new THREE.Color(0xff3b2f);
const PLANKTON = new THREE.Color(0x5fa04a);
const FLESH = new THREE.Color(0xcbb09a);
const BACTERIA = new THREE.Color(0xe0c27a);
const SWIMMING = new THREE.Vector3(0.5, -0.08, 1).normalize();
const OUTSIDE = new THREE.Vector3(0.5, 0.16, 1).normalize();
const FULL_PLANT = 300;
const PLACE = 10;
const SEAFLOOR = 14;
const CALL_REACH = 3;

const intentColors = Object.fromEntries(Object.entries(INTENTS)
  .map(([intent, { color }]) => [intent, new THREE.Color(color)])) as Record<Intent, THREE.Color>;

function near(value: number, center: number, width: number) {
  return value - width * Math.round((value - center) / width);
}

function locate(target: THREE.Vector3, p: Position, center: THREE.Vector3, width: number) {
  return target.set(near(p[0], center.x, width), p[1], near(p[2], center.z, width));
}

function selectionRing() {
  const points = Array.from({ length: 64 }, (_, i) =>
    new THREE.Vector3(Math.cos(i * TAU / 64), Math.sin(i * TAU / 64), 0));
  return new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(points),
    new THREE.LineBasicMaterial({ color: 0xfff7cd, depthTest: false, transparent: true, opacity: 0.8 }));
}

export class WorldRenderer {
  private readonly gl: THREE.WebGLRenderer;
  private readonly camera = new THREE.PerspectiveCamera(48, 1, 0.04, 900);
  private readonly scene = new THREE.Scene();
  private readonly controls: OrbitControls;
  private readonly sea = new Water(this.scene);
  private readonly grazers = new Batch(this.scene, grazer(), skin(0.3));
  private readonly hunters = new Batch(this.scene, hunter(), skin(0.42));
  private readonly plants = new Batch(this.scene, plankton(), skin(0.12));
  private readonly carrion = new Batch(this.scene, remains(), skin(0.2));
  private readonly arrows = new Batch(this.scene, arrow(), skin(1));
  private readonly calls = new Batch(this.scene, new THREE.PlaneGeometry(2, 2), calls());
  private readonly trails = new Trails(this.scene);
  private readonly vents = new Vents(this.scene);
  private readonly bounds = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1)),
    new THREE.LineBasicMaterial({ color: 0x7fa6b5, transparent: true, opacity: 0.35 }),
  );
  private readonly ring = selectionRing();
  private readonly observer: ResizeObserver;
  private readonly pointer = new THREE.Vector2();
  private readonly raycaster = new THREE.Raycaster();
  private readonly sphere = new THREE.Sphere();
  private readonly temp = new THREE.Vector3();
  private readonly position = new THREE.Vector3();
  private readonly direction = new THREE.Quaternion();
  private readonly quat = new THREE.Quaternion();
  private readonly size = new THREE.Vector3();
  private readonly matrix = new THREE.Matrix4();
  private readonly viewPos = new THREE.Vector3();
  private readonly color = new THREE.Color();
  private readonly origin = new THREE.Vector3();
  private readonly offset = new THREE.Vector3();
  private readonly selected = new THREE.Vector3();
  private readonly previous = new Map<number, WorldOrganismState>();
  private pickPoints = new Float32Array(0);
  private pickCount = 0;
  private drawnOrganisms: WorldOrganismState[] = [];
  private frame = 0;
  private lastTime = 0;
  private lastTick = 0;
  private interpolationMs = 0;
  private focusedId: number | null = null;
  private mind: OrganismState | null = null;
  private hoverId: number | null = null;
  private desiredDistance: number | null = null;
  private pointerStart: [number, number] | null = null;
  private dirty = true;
  private overview = false;
  private snapshot: WorldSnapshot | null = null;
  private newestFood = 0;
  private visibility: RenderVisibility = DEFAULT_VISIBILITY;

  constructor(private canvas: HTMLCanvasElement, private options: WorldRendererOptions) {
    this.gl = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
    this.gl.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.ring.visible = this.bounds.visible = false;
    this.ring.renderOrder = 4;
    this.scene.add(this.bounds, this.ring);
    this.camera.position.copy(SWIMMING).multiplyScalar(16);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.14;
    this.controls.minDistance = 1.5;
    this.controls.zoomSpeed = 1.15;
    this.controls.rotateSpeed = 0.7;
    this.controls.addEventListener('change', this.invalidate);
    this.controls.addEventListener('start', this.interruptZoom);
    canvas.addEventListener('pointerdown', this.onDown);
    canvas.addEventListener('pointermove', this.onMove);
    canvas.addEventListener('pointerup', this.onUp);
    canvas.addEventListener('pointerleave', this.onLeave);
    canvas.addEventListener('pointercancel', this.onLeave);
    this.observer = new ResizeObserver(this.resize);
    this.observer.observe(canvas);
    this.resize();
    this.frame = requestAnimationFrame(this.animate);
  }

  private invalidate = () => { this.dirty = true; };
  private interruptZoom = () => { this.desiredDistance = null; };
  private resize = () => {
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    if (!w || !h) return;
    this.gl.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    if (this.overview) this.resetCamera(true);
    this.dirty = true;
  };

  setWorld(world: WorldSnapshot) {
    const previous = this.snapshot;
    this.snapshot = world;
    this.previous.clear();
    this.trails.clear();
    this.vents.open(world.vents);
    this.lastTick = this.interpolationMs = 0;
    this.newestFood = world.foods.at(-1)?.id ?? 0;
    this.pickCount = 0;
    this.setHover(null);
    const { width, sunlight: { surface } } = world;
    this.bounds.scale.set(width, surface, width);
    this.bounds.position.copy(this.bounds.scale).divideScalar(2);
    this.controls.maxDistance = width * 4;
    this.camera.far = width * 9;
    this.camera.updateProjectionMatrix();
    if (!previous || previous.rng_seed !== world.rng_seed || previous.width !== width) {
      this.resetCamera();
    }
    this.dirty = true;
  }

  showTick(world: WorldSnapshot) {
    if (!this.snapshot) return this.setWorld(world);
    const now = performance.now();
    this.interpolationMs = this.lastTick ? THREE.MathUtils.clamp(now - this.lastTick, 9, 220) : 90;
    this.lastTick = now;
    this.previous.clear();
    for (const o of this.snapshot.organisms) this.previous.set(o.id, o);
    this.snapshot = world;
    this.trace(world);
    this.dirty = true;
  }

  private trace(world: WorldSnapshot) {
    const start = this.trails.cursor;
    for (const o of world.organisms) {
      const from = this.previous.get(o.id);
      if (!from || from.position === o.position) continue;
      this.position.fromArray(from.position);
      locate(this.temp, o.position, this.position, world.width).sub(this.position);
      const dash = THREE.MathUtils.smoothstep(o.thrust, 0.85, 1);
      this.color.copy(intentColors[intentOf(o)]).lerp(PALE, 0.6 * dash);
      this.trails.add(this.position, this.temp, this.color, (0.03 + 0.02 * o.length) * (1 + dash), world.turn);
      if (o.damage_taken_last_turn > 0) this.burst(from.position, 0.7, world.turn);
    }
    const seen = this.newestFood;
    for (let i = world.foods.length - 1; i >= 0 && world.foods[i].id > seen; i--) {
      const { id, kind, position } = world.foods[i];
      this.newestFood = Math.max(this.newestFood, id);
      if (kind === 'Corpse') this.burst(position, 1.5, world.turn);
    }
    this.trails.commit(start);
  }

  private burst(at: Position, reach: number, turn: number) {
    this.position.fromArray(at);
    for (let i = 0; i < 7; i++) {
      this.temp.set(Math.sin(i * 2.4 + turn), Math.cos(i * 1.7 + turn), Math.sin(i * 4.1 + 2 * turn)).setLength(reach);
      this.trails.add(this.position, this.temp, BLOOD, 0.05, turn);
    }
  }

  setVisibility(visibility: RenderVisibility) {
    this.visibility = visibility;
    this.dirty = true;
  }

  showMind(organism: OrganismState | null) {
    this.mind = organism;
    this.dirty = true;
  }

  setFocusedOrganismId(id: number | null) {
    this.focusedId = id;
    this.controls.enablePan = id == null;
    this.desiredDistance = null;
    if (id != null && this.snapshot && findOrganism(this.snapshot, id)) {
      this.setOverview(false);
      this.desiredDistance = 11;
    }
    this.dirty = true;
  }

  private setOverview(overview: boolean) {
    this.overview = overview;
    this.options.onOverviewChange(overview);
  }

  private liveliest(world: WorldSnapshot) {
    const places = new Map<string, { score: number; count: number; sum: THREE.Vector3 }>();
    for (const o of world.organisms) {
      const key = o.position.map((v) => Math.floor(v / PLACE)).join();
      const place = places.get(key) ?? { score: 0, count: 0, sum: new THREE.Vector3() };
      place.score += isHunter(o) ? 12 : 1;
      place.count++;
      place.sum.add(this.temp.fromArray(o.position));
      places.set(key, place);
    }
    let best = null;
    for (const place of places.values()) if (!best || place.score > best.score) best = place;
    return best ? best.sum.divideScalar(best.count) : this.bounds.position;
  }

  resetCamera(overview = false) {
    if (!this.snapshot) return;
    const { width, sunlight: { surface } } = this.snapshot;
    this.setOverview(overview);
    this.desiredDistance = null;
    const { target } = this.controls;
    if (overview) {
      const halfAngle = THREE.MathUtils.degToRad(this.camera.fov / 2);
      const limiting = Math.atan(Math.tan(halfAngle) * Math.min(1, this.camera.aspect));
      target.copy(this.bounds.position);
      this.camera.position.copy(OUTSIDE).multiplyScalar((width * 0.8) / Math.sin(limiting)).add(target);
    } else {
      target.copy(this.liveliest(this.snapshot));
      target.y = Math.min(target.y, surface - 4);
      this.camera.position.copy(SWIMMING).multiplyScalar(Math.min(width * 0.44, 20)).add(target);
    }
    this.controls.update();
    this.dirty = true;
  }

  private pose(o: WorldOrganismState, width: number, t: number) {
    locate(this.position, o.position, this.origin, width);
    this.direction.fromArray(o.facing);
    const from = t < 1 ? this.previous.get(o.id) : undefined;
    if (from) {
      locate(this.temp, from.position, this.position, width);
      this.position.lerp(this.temp, 1 - t);
      this.direction.slerp(this.quat.fromArray(from.facing), 1 - t);
    }
    return from ? THREE.MathUtils.lerp(from.thrust, o.thrust, t) : o.thrust;
  }

  private animate = (time: number) => {
    this.frame = requestAnimationFrame(this.animate);
    const dt = Math.min(0.1, Math.max(0, time - this.lastTime) / 1000);
    this.lastTime = time;
    const world = this.snapshot;
    if (!world) return;
    const width = world.width;
    const t = this.interpolationMs ? THREE.MathUtils.clamp((time - this.lastTick) / this.interpolationMs, 0, 1) : 1;
    if (this.interpolationMs) {
      this.dirty = true;
      water.clock.value += dt;
      if (time - this.lastTick > 400) {
        this.interpolationMs = 0;
        this.previous.clear();
      }
    }
    const target = this.controls.target;
    this.origin.copy(target);
    const focus = findOrganism(world, this.focusedId);
    if (focus) {
      this.pose(focus, width, t);
      this.selected.copy(this.position);
      this.offset.subVectors(this.camera.position, target);
      if (this.desiredDistance != null) {
        const r = THREE.MathUtils.lerp(this.offset.length(), this.desiredDistance, 1 - Math.exp(-8 * dt));
        this.offset.setLength(r);
        if (Math.abs(r - this.desiredDistance) < 0.004) this.desiredDistance = null;
      }
      if (target.distanceToSquared(this.selected) < 1e-7) target.copy(this.selected);
      else target.lerp(this.selected, 1 - Math.exp(-14 * dt));
      this.camera.position.copy(target).add(this.offset);
    }
    this.controls.update();
    if (!this.dirty) return;
    this.dirty = false;
    this.camera.updateMatrixWorld();
    this.origin.copy(this.overview ? this.bounds.position : target);
    this.sea.fill(world);
    this.sea.look(this.camera, this.origin, this.controls.getDistance(), this.overview, this.gl.domElement.height);
    this.draw(world, t, focus);
    this.trails.show(world.turn - 1 + t, this.visibility.trails && this.visibility.organisms);
    this.gl.render(this.scene, this.camera);
  };

  private paint(o: WorldOrganismState) {
    const { h, s } = this.color.setRGB(o.color.r, o.color.g, o.color.b).getHSL({ h: 0, s: 0, l: 0 });
    const meat = THREE.MathUtils.smoothstep(o.diet, 0.3, 0.7);
    const shade = Math.sin(TAU * h) * Math.min(1, 2 * s);
    const hue = THREE.MathUtils.lerp(0.58 + 0.15 * shade, 1.02 + 0.09 * shade, meat);
    return this.color.setHSL(hue % 1, 0.72 + 0.16 * meat, 0.6 + 0.09 * Math.cos(TAU * h));
  }

  private draw(world: WorldSnapshot, t: number, focus: WorldOrganismState | null) {
    const width = world.width, distance = this.controls.getDistance();
    const far = this.overview ? Infinity : distance + water.sight.value;
    this.bounds.visible = this.overview;
    this.vents.draw((place) => this.temp.set(near(place.x, this.origin.x, width), place.y, near(place.z, this.origin.z, width)));
    const halfHeight = Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2));
    const halfWidth = this.camera.aspect * halfHeight;
    const front = this.overview ? 0 : Math.max(0, distance * 0.5 - 1);
    const clock = water.clock.value;
    const visible = (r: number) => {
      const q = this.viewPos.copy(this.position).applyMatrix4(this.camera.matrixWorldInverse);
      const depth = -q.z;
      if (depth < front + r || depth > far ||
          Math.abs(q.x) > depth * halfWidth + r * 1.3 ||
          Math.abs(q.y) > depth * halfHeight + r * 1.3) return false;
      return !(focus && depth < distance - r && q.x * q.x + q.y * q.y < (r + 0.26) ** 2);
    };
    this.plants.begin(world.foods.length);
    this.carrion.begin(world.foods.length);
    if (this.visibility.food) {
      for (const food of world.foods) {
        locate(this.position, food.position, this.origin, width);
        const radius = world.food_radius * THREE.MathUtils.clamp(1.15 * Math.cbrt(food.energy / FULL_PLANT), 0.4, 1.8);
        if (!visible(radius)) continue;
        const [x, , z] = food.position;
        this.direction.set(Math.sin(5.3 * x), Math.cos(2.7 * z), Math.sin(3.1 * z), Math.cos(4.1 * x)).normalize();
        this.matrix.compose(this.position, this.direction, this.size.setScalar(radius));
        const plant = food.kind === 'Plant';
        this.color.copy(!plant ? FLESH : food.position[1] < SEAFLOOR ? BACTERIA : PLANKTON).offsetHSL(plant ? 0.04 * Math.sin(9.1 * x) : 0, 0, 0);
        (plant ? this.plants : this.carrion).add(this.matrix, this.color);
      }
    }
    this.plants.end();
    this.carrion.end();

    this.grazers.begin(world.organisms.length);
    this.hunters.begin(world.organisms.length);
    this.arrows.begin(SIGNALS.length);
    this.calls.begin(world.organisms.length);
    this.ring.visible = false;
    this.pickCount = 0;
    this.drawnOrganisms = world.organisms;
    if (this.pickPoints.length < 4 * world.organisms.length) {
      this.pickPoints = new Float32Array(4 * THREE.MathUtils.ceilPowerOfTwo(world.organisms.length));
    }
    if (this.visibility.organisms) {
      for (let index = 0; index < world.organisms.length; index++) {
        const o = world.organisms[index];
        const thrust = this.pose(o, width, t);
        const radius = world.organism_radius * o.length;
        const focused = o.id === this.focusedId;
        if (!focused && !visible(2 * radius)) continue;
        this.position.toArray(this.pickPoints, this.pickCount);
        this.pickPoints[this.pickCount + 3] = index;
        this.pickCount += 4;
        this.paint(o);
        if (o.damage_taken_last_turn > 0) this.color.lerp(WOUNDED, 0.7);
        if (o.id === this.hoverId || focused) this.color.lerp(PALE, 0.3);
        this.matrix.compose(this.position, this.direction, this.size.setScalar(radius));
        (isHunter(o) ? this.hunters : this.grazers).add(this.matrix, this.color, 9 * clock + o.id * 2.4, 0.12 + 0.75 * thrust);
        if (o.calling && !this.overview) this.calls.add(this.matrix, intentColors.court, o.id * 0.37, CALL_REACH);
        if (focused) this.select(radius);
      }
    }
    this.grazers.end();
    this.hunters.end();
    this.arrows.end();
    this.calls.end();
  }

  private select(radius: number) {
    this.ring.visible = true;
    this.ring.position.copy(this.position);
    this.ring.quaternion.copy(this.camera.quaternion);
    this.ring.scale.setScalar(radius * 2.7);
    const mind = this.mind;
    if (!this.visibility.pulls || mind?.id !== this.focusedId) return;
    SIGNALS.forEach((signal, i) => {
      const want = mind.drives[MOTORS.length + i];
      const { ahead, up, right } = mind.smells[i];
      this.offset.set(ahead, up, right).applyQuaternion(this.direction).multiplyScalar(want);
      const pull = this.offset.length();
      if (pull < 0.05) return;
      this.offset.divideScalar(pull);
      this.quat.setFromUnitVectors(this.temp.set(1, 0, 0), this.offset);
      this.temp.copy(this.position).addScaledVector(this.offset, radius * 2.8);
      this.size.set(0.3 + 1.4 * Math.min(1, pull), 0.45, 0.45);
      this.arrows.add(this.matrix.compose(this.temp, this.quat, this.size), this.color.set(SIGNAL_COLORS[signal]));
    });
  }

  private pick(event: PointerEvent) {
    const snapshot = this.snapshot;
    if (!snapshot || !this.visibility.organisms) return null;
    const rect = this.canvas.getBoundingClientRect();
    this.pointer.set(2 * (event.clientX - rect.left) / rect.width - 1, 1 - 2 * (event.clientY - rect.top) / rect.height);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    let best = Infinity;
    let found = null;
    const pixel = 2 * Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2)) / rect.height;
    for (let i = 0; i < this.pickCount; i += 4) {
      const organism = this.drawnOrganisms[this.pickPoints[i + 3]];
      this.sphere.center.fromArray(this.pickPoints, i);
      const d = this.camera.position.distanceTo(this.sphere.center);
      this.sphere.radius = Math.max(1.3 * organism.length * snapshot.organism_radius, 5 * pixel * d);
      const hit = this.raycaster.ray.intersectSphere(this.sphere, this.temp);
      if (!hit) continue;
      const distance = hit.distanceToSquared(this.camera.position);
      if (distance >= best) continue;
      best = distance;
      found = organism;
    }
    return found && findOrganism(snapshot, found.id) ? found.id : null;
  }

  private setHover(id: number | null) {
    if (id === this.hoverId) return;
    this.hoverId = id;
    this.canvas.style.cursor = id == null ? 'grab' : 'pointer';
    this.options.onHover(id);
    this.dirty = true;
  }

  private onDown = (event: PointerEvent) => {
    this.pointerStart = event.isPrimary && event.button === 0 ? [event.clientX, event.clientY] : null;
    this.setHover(null);
  };

  private onMove = (event: PointerEvent) => {
    if (event.buttons || event.pointerType === 'touch') return;
    this.setHover(this.pick(event));
  };

  private onUp = (event: PointerEvent) => {
    const start = this.pointerStart;
    this.pointerStart = null;
    if (start && Math.hypot(event.clientX - start[0], event.clientY - start[1]) < 4) {
      const picked = this.pick(event);
      if (picked != null || this.focusedId != null) this.options.onPick(picked);
    }
  };

  private onLeave = () => {
    this.pointerStart = null;
    this.setHover(null);
  };

  dispose() {
    cancelAnimationFrame(this.frame);
    this.observer.disconnect();
    this.canvas.removeEventListener('pointerdown', this.onDown);
    this.canvas.removeEventListener('pointermove', this.onMove);
    this.canvas.removeEventListener('pointerup', this.onUp);
    this.canvas.removeEventListener('pointerleave', this.onLeave);
    this.canvas.removeEventListener('pointercancel', this.onLeave);
    this.controls.removeEventListener('change', this.invalidate);
    this.controls.removeEventListener('start', this.interruptZoom);
    this.controls.dispose();
    for (const part of [this.grazers, this.hunters, this.plants, this.carrion, this.arrows, this.calls, this.trails, this.vents, this.sea]) {
      part.dispose();
    }
    for (const lines of [this.bounds, this.ring]) {
      lines.geometry.dispose();
      lines.material.dispose();
    }
    this.gl.dispose();
  }
}
