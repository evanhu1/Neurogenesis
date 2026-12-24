import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  CUES, type OrganismId, type OrganismState, type Vec3, type WorldOrganismState, type WorldSnapshot,
} from '../types';
import { CUE_COLORS, tone } from '../ui/colors';
import { harm, INTENTS, intentOf, type Intent } from '../ui/intent';
import { crowd, findOrganism, lengthOf } from '../world';
import { animal, arrow, Batch, mouth, skin } from './creatures';
import { CAPACITY, NOBODY, Trails } from './trails';
import { Water, water } from './water';

export const DEFAULT_VISIBILITY = Object.freeze({
  organisms: true,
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
const VIEW = new THREE.Vector3(0.5, 0.16, 1).normalize();
const PLACE = 6;
const GASH = 0.1;
const FAINT = 0.05;
const STILL = 1e-6;
const TRAIL = 22;
const STAIN = 10;

const intentColors = Object.fromEntries(Object.entries(INTENTS)
  .map(([intent, { color }]) => [intent, new THREE.Color(color)])) as Record<Intent, THREE.Color>;

function near(value: number, center: number, width: number) {
  return value - width * Math.round((value - center) / width);
}

function locate(target: THREE.Vector3, p: Vec3, center: THREE.Vector3, width: number) {
  return target.set(near(p[0], center.x, width), near(p[1], center.y, width), near(p[2], center.z, width));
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
  private readonly animals = new Batch(this.scene, animal(), skin(0.3));
  private readonly mouths = new Batch(this.scene, mouth(), skin(0.5));
  private readonly arrows = new Batch(this.scene, arrow(), skin(1));
  private readonly trails = new Trails(this.scene);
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
  private readonly euler = new THREE.Euler();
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
  private visibility: RenderVisibility = DEFAULT_VISIBILITY;

  constructor(private canvas: HTMLCanvasElement, private options: WorldRendererOptions) {
    this.gl = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.gl.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.ring.visible = this.bounds.visible = false;
    this.ring.renderOrder = 4;
    this.scene.add(this.bounds, this.ring);
    this.camera.position.copy(VIEW).multiplyScalar(10);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.14;
    this.controls.minDistance = 1;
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
    this.lastTick = this.interpolationMs = 0;
    this.pickCount = 0;
    this.setHover(null);
    const { width } = world;
    water.width.value = width;
    this.bounds.scale.setScalar(width);
    this.bounds.position.setScalar(width / 2);
    this.controls.maxDistance = width * 4;
    this.camera.far = width * 9;
    this.camera.updateProjectionMatrix();
    if (!previous || previous.rng_seed !== world.rng_seed || previous.width !== width) {
      this.resetCamera();
    }
    this.dirty = true;
  }

  showTick(world: WorldSnapshot, killed: OrganismId[]) {
    if (!this.snapshot) return this.setWorld(world);
    const now = performance.now();
    this.interpolationMs = this.lastTick ? THREE.MathUtils.clamp(now - this.lastTick, 9, 220) : 90;
    this.lastTick = now;
    this.previous.clear();
    for (const o of this.snapshot.organisms) this.previous.set(o.id, o);
    this.snapshot = world;
    this.trace(world, killed);
    this.dirty = true;
  }

  private trace(world: WorldSnapshot, killed: OrganismId[]) {
    const start = this.trails.cursor, span = Math.min(TRAIL, (0.8 * CAPACITY) / world.organisms.length);
    for (const o of world.organisms) {
      const from = this.previous.get(o.id);
      if (!from) continue;
      if (harm(o) > GASH) this.scatter(from, 0.25, world.turn);
      this.position.fromArray(from.position);
      locate(this.temp, o.position, this.position, world.width).sub(this.position);
      if (this.temp.lengthSq() < STILL) continue;
      this.trails.add(o.id, this.position, this.temp, intentColors[intentOf(o)], 0.02 + 0.02 * lengthOf(o.energy), world.turn, span);
    }
    for (const id of killed) {
      const victim = this.previous.get(id);
      if (victim) this.scatter(victim, 0.55, world.turn);
    }
    this.trails.commit(start);
  }

  private scatter({ position, skin }: WorldOrganismState, reach: number, turn: number) {
    this.position.fromArray(position);
    this.paint(skin);
    for (let i = 0; i < 7; i++) {
      this.temp.set(Math.sin(i * 2.4 + turn), Math.cos(i * 1.7 + turn), Math.sin(i * 4.1 + 2 * turn)).setLength(reach);
      this.trails.add(NOBODY, this.position, this.temp, this.color, 0.025, turn, STAIN);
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
    const star = this.snapshot && findOrganism(this.snapshot, id);
    if (star) {
      this.setOverview(false);
      this.desiredDistance = 2.5 + 5 * lengthOf(star.energy);
    }
    this.dirty = true;
  }

  private setOverview(overview: boolean) {
    this.overview = overview;
    this.options.onOverviewChange(overview);
  }

  resetCamera(overview = false) {
    if (!this.snapshot) return;
    const { width, organisms } = this.snapshot;
    this.setOverview(overview);
    this.desiredDistance = null;
    const { target } = this.controls;
    target.copy(this.bounds.position);
    let distance = Math.min(width * 0.44, 12);
    if (overview) {
      const halfAngle = THREE.MathUtils.degToRad(this.camera.fov / 2);
      const limiting = Math.atan(Math.tan(halfAngle) * Math.min(1, this.camera.aspect));
      distance = (width * 0.8) / Math.sin(limiting);
    } else {
      const lively = crowd(organisms, PLACE);
      if (lively.length) target.fromArray(lively[lively.length >> 1].position);
    }
    this.camera.position.copy(VIEW).multiplyScalar(distance).add(target);
    this.controls.update();
    this.dirty = true;
  }

  private pose(o: WorldOrganismState, width: number, t: number) {
    locate(this.position, o.position, this.origin, width);
    const from = t < 1 ? this.previous.get(o.id) : undefined;
    if (!from) return o;
    this.position.lerp(locate(this.temp, from.position, this.position, width), 1 - t);
    return from;
  }

  private aim(from: Vec3, to: Vec3, t: number) {
    const { x, y, z } = this.temp.fromArray(from).lerp(this.offset.fromArray(to), t);
    this.direction.setFromEuler(this.euler.set(0, Math.atan2(-z, x), Math.atan2(y, Math.hypot(x, z)), 'YZX'));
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
    this.sea.look(this.camera, this.origin, this.controls.getDistance(), this.overview, this.gl.domElement.height);
    this.draw(world, t, focus);
    this.trails.show(world.turn - 1 + t, focus?.id ?? NOBODY, this.visibility.trails && this.visibility.organisms);
    this.gl.render(this.scene, this.camera);
  };

  private paint([red, green, blue]: Vec3) {
    return this.color.setRGB(tone(red), tone(green), tone(blue), THREE.SRGBColorSpace);
  }

  private draw(world: WorldSnapshot, t: number, focus: WorldOrganismState | null) {
    const width = world.width, distance = this.controls.getDistance();
    const far = this.overview ? Infinity : distance + water.sight.value;
    this.bounds.visible = this.overview;
    const halfHeight = Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2));
    const halfWidth = this.camera.aspect * halfHeight;
    const front = this.overview ? 0 : Math.max(0, distance * 0.5 - 0.6);
    const clock = water.clock.value;
    const visible = (r: number) => {
      const q = this.viewPos.copy(this.position).applyMatrix4(this.camera.matrixWorldInverse);
      const depth = -q.z;
      if (depth < front + r || depth > far ||
          Math.abs(q.x) > depth * halfWidth + r * 1.3 ||
          Math.abs(q.y) > depth * halfHeight + r * 1.3) return false;
      return !(focus && depth < distance - r && q.x * q.x + q.y * q.y < (r + 0.16) ** 2);
    };
    this.animals.begin(world.organisms.length);
    this.mouths.begin(world.organisms.length);
    this.arrows.begin(CUES.length);
    this.ring.visible = false;
    this.pickCount = 0;
    this.drawnOrganisms = world.organisms;
    if (this.pickPoints.length < 4 * world.organisms.length) {
      this.pickPoints = new Float32Array(4 * THREE.MathUtils.ceilPowerOfTwo(world.organisms.length));
    }
    if (this.visibility.organisms) {
      for (let index = 0; index < world.organisms.length; index++) {
        const o = world.organisms[index];
        const from = this.pose(o, width, t);
        const radius = world.organism_radius * lengthOf(THREE.MathUtils.lerp(from.energy, o.energy, t));
        const focused = o.id === this.focusedId;
        if (!focused && !visible(2 * radius)) continue;
        this.position.toArray(this.pickPoints, this.pickCount);
        this.pickPoints[this.pickCount + 3] = index;
        this.pickCount += 4;
        this.aim(from.facing, o.facing, t);
        this.matrix.compose(this.position, this.direction, this.size.setScalar(radius));
        this.paint(o.skin).lerp(WOUNDED, Math.min(0.8, 3 * harm(o)));
        if (o.id === this.hoverId || focused) this.color.lerp(PALE, 0.3);
        this.animals.add(this.matrix, this.color, 9 * clock + o.id * 2.4, 0.12 + 0.75 * THREE.MathUtils.lerp(from.thrust, o.thrust, t));
        this.mouths.add(this.matrix, this.paint(o.mouth));
        if (focused) this.select(radius);
      }
    }
    this.animals.end();
    this.mouths.end();
    this.arrows.end();
  }

  private select(radius: number) {
    this.ring.visible = true;
    this.ring.position.copy(this.position);
    this.ring.quaternion.copy(this.camera.quaternion);
    this.ring.scale.setScalar(radius * 2.7);
    const mind = this.mind;
    if (!this.visibility.pulls || mind?.id !== this.focusedId) return;
    for (const cue of CUES) {
      this.offset.fromArray(mind.cues[cue]).multiplyScalar(mind.drives[cue]);
      const pull = this.offset.length();
      if (pull < FAINT) continue;
      this.offset.divideScalar(pull);
      this.quat.setFromUnitVectors(this.temp.set(1, 0, 0), this.offset);
      this.temp.copy(this.position).addScaledVector(this.offset, radius * 2.8);
      this.size.set(0.2 + 0.9 * Math.sqrt(pull), 0.28, 0.28);
      this.arrows.add(this.matrix.compose(this.temp, this.quat, this.size), this.color.set(CUE_COLORS[cue]));
    }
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
      this.sphere.radius = Math.max(1.3 * lengthOf(organism.energy) * snapshot.organism_radius, 5 * pixel * d);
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
    for (const part of [this.animals, this.mouths, this.arrows, this.trails, this.sea]) {
      part.dispose();
    }
    for (const lines of [this.bounds, this.ring]) {
      lines.geometry.dispose();
      lines.material.dispose();
    }
    this.gl.dispose();
  }
}
