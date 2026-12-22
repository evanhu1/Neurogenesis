import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { Position, TickDelta, WorldOrganismState, WorldSnapshot } from '../types';
import { applyTickDelta, findOrganism } from './delta';
import {
  Batch, disposeObject, outcrop, remains, sprout, organismBody, organismEyes, urchin,
  visionCap, type RenderVisibility,
} from './worldCanvas';

export type WorldRendererOptions = {
  onPick: (organism: WorldOrganismState | null) => void;
  onHover: (id: number | null) => void;
};

const TAU = Math.PI * 2;
const DAYLIGHT = new THREE.Color(0xf5fbfd);
const DAMAGE = new THREE.Color(0xff735c);
const CAMERA_AXIS = new THREE.Vector3(0.65, 0.42, 1).normalize();

function surface(shininess: number, specular: number) {
  return new THREE.MeshPhongMaterial({ vertexColors: true, shininess, specular });
}

// Nearest periodic image to the viewer (or the start of a movement).
function near(value: number, center: number, width: number) {
  return value - width * Math.round((value - center) / width);
}

function locate(target: THREE.Vector3, p: Position, center: THREE.Vector3, width: number) {
  return target.set(near(p[0], center.x, width), near(p[1], center.y, width), near(p[2], center.z, width));
}

function selectionRing() {
  const points = Array.from({ length: 64 }, (_, i) =>
    new THREE.Vector3(Math.cos(i * TAU / 64), Math.sin(i * TAU / 64), 0));
  return new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(points),
    new THREE.LineBasicMaterial({ color: 0xfff7cd, depthTest: false, transparent: true, opacity: 0.95 }));
}

/** An orbiting camera and a single periodic copy of the simulation volume.
 * Instances are shared by all visible bodies. Only motion is interpolated.
 * Selection, metrics and lookups always refer to the most recent sim tick.
 */
export class WorldRenderer {
  private readonly gl: THREE.WebGLRenderer;
  private readonly camera = new THREE.PerspectiveCamera(48, 1, 0.04, 500);
  private readonly scene = new THREE.Scene();
  private readonly controls: OrbitControls;
  private readonly fog = new THREE.Fog(0x0b2937, 3, 30);
  private readonly organismBodies = new Batch(this.scene, organismBody(), surface(38, 0x627b82));
  private readonly eyes = new Batch(this.scene, organismEyes(), surface(65, 0x233742));
  private readonly sprouts = new Batch(this.scene, sprout(), surface(14, 0x194334));
  private readonly carrion = new Batch(this.scene, remains(), surface(8, 0x4b3311));
  private readonly rocks = new Batch(this.scene, outcrop(), surface(6, 0x0c1726));
  private readonly hazards = new Batch(this.scene, urchin(), surface(25, 0x3f1431));
  private readonly bounds = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1)),
    new THREE.LineBasicMaterial({ color: 0x8ac5d1, transparent: true, opacity: 0.44, fog: false }),
  );
  private readonly ring = selectionRing();
  private cap: THREE.Group | null = null;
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
  private readonly axis = new THREE.Vector3(0, 1, 0);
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
  private hoverId: number | null = null;
  private desiredDistance: number | null = null;
  private pointerStart: [number, number] | null = null;
  private dirty = true;
  private overview = false;
  private snapshot: WorldSnapshot | null = null;
  private visibility: RenderVisibility = { organisms: true, plants: true, terrain: true, vision: true };

  constructor(private canvas: HTMLCanvasElement, private options: WorldRendererOptions) {
    this.gl = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
    this.gl.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.scene.fog = this.fog;
    const skylight = new THREE.HemisphereLight(0xc5ecff, 0x7282a7, 1.55);
    const key = new THREE.DirectionalLight(0xfff7da, 2.15);
    key.position.set(-3, 5, 3);
    const rim = new THREE.DirectionalLight(0x7ce8ff, 1.75);
    rim.position.set(2, 1, -4);
    this.ring.visible = this.bounds.visible = false;
    this.ring.renderOrder = 4;
    this.scene.add(skylight, key, rim, this.bounds, this.ring);
    this.camera.position.copy(CAMERA_AXIS).multiplyScalar(16);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.14;
    this.controls.minDistance = 0.9;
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
    this.lastTick = this.interpolationMs = 0;
    this.pickCount = 0;
    this.setHover(null);
    if (!previous || previous.vision_half_angle_deg !== world.vision_half_angle_deg ||
        previous.fovea_half_angle_deg !== world.fovea_half_angle_deg) {
      if (this.cap) disposeObject(this.cap);
      this.cap = visionCap(world.vision_half_angle_deg, world.fovea_half_angle_deg);
      this.cap.visible = false;
      this.scene.add(this.cap);
    }
    const width = world.config.world_width;
    this.bounds.scale.setScalar(width);
    this.bounds.position.setScalar(width / 2);
    this.controls.maxDistance = width * 6;
    this.camera.far = width * 9;
    this.camera.updateProjectionMatrix();
    if (!previous || previous.rng_seed !== world.rng_seed || previous.config.world_width !== width) {
      this.resetCamera();
    }
    this.dirty = true;
  }

  getSnapshot() { return this.snapshot; }

  applyDelta(delta: TickDelta) {
    if (!this.snapshot) return;
    const now = performance.now();
    this.interpolationMs = this.lastTick ? THREE.MathUtils.clamp(now - this.lastTick, 9, 220) : 90;
    this.lastTick = now;
    this.previous.clear();
    for (const o of this.snapshot.organisms) this.previous.set(o.id, o);
    this.snapshot = applyTickDelta(this.snapshot, delta);
    this.dirty = true;
  }

  setVisibility(visibility: RenderVisibility) {
    this.visibility = visibility;
    this.dirty = true;
  }

  setFocusedOrganismId(id: number | null) {
    this.focusedId = id;
    this.controls.enablePan = id == null;
    this.desiredDistance = null;
    if (id != null && this.snapshot) {
      this.overview = false;
      const o = findOrganism(this.snapshot, id);
      if (o) {
        // Fit the whole cap, including views down its axis. A unit sphere
        // tangent to the projection plane subtends asin(1 / distance).
        const distance = (o.vision_distance + 0.4) / Math.sin(this.limitingAngle());
        this.desiredDistance = THREE.MathUtils.clamp(distance, 3.3, this.controls.maxDistance);
      }
    }
    this.dirty = true;
  }

  private limitingAngle() {
    const halfAngle = THREE.MathUtils.degToRad(this.camera.fov / 2);
    return Math.atan(Math.tan(halfAngle) * Math.min(1, this.camera.aspect));
  }

  resetCamera(overview = false) {
    if (!this.snapshot) return;
    const width = this.snapshot.config.world_width;
    const limiting = this.limitingAngle();
    const distance = overview
      ? (width * 0.91) / Math.sin(limiting)
      : Math.min(width * 0.44, 17);
    this.overview = overview;
    this.desiredDistance = null;
    this.controls.target.setScalar(width / 2);
    this.camera.position.copy(CAMERA_AXIS).multiplyScalar(distance).add(this.controls.target);
    this.controls.update();
    this.dirty = true;
  }

  private pose(o: WorldOrganismState, width: number, t: number) {
    locate(this.position, o.position, this.origin, width);
    this.direction.fromArray(o.facing);
    const from = t < 1 ? this.previous.get(o.id) : undefined;
    if (from) {
      // Interpolate on the short side of every wrap, including during a
      // camera follow. A crossing never flies back across the whole world.
      locate(this.temp, from.position, this.position, width);
      this.position.lerp(this.temp, 1 - t);
      this.direction.slerp(this.quat.fromArray(from.facing), 1 - t);
    }
  }

  private animate = (time: number) => {
    this.frame = requestAnimationFrame(this.animate);
    const dt = Math.min(0.1, Math.max(0, time - this.lastTime) / 1000);
    this.lastTime = time;
    const world = this.snapshot;
    if (!world) return;
    const width = world.config.world_width;
    const t = this.interpolationMs ? THREE.MathUtils.clamp((time - this.lastTick) / this.interpolationMs, 0, 1) : 1;
    if (this.interpolationMs) {
      this.dirty = true;
      if (t >= 1) {
        this.interpolationMs = 0;
        this.previous.clear();
      }
    }
    const target = this.controls.target;
    this.origin.copy(target);
    const focus = this.focusedId == null ? null : findOrganism(world, this.focusedId);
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
    this.draw(world, t, focus);
    this.gl.render(this.scene, this.camera);
  };

  private draw(world: WorldSnapshot, t: number, focus: WorldOrganismState | null) {
    const width = world.config.world_width, distance = this.controls.getDistance();
    this.bounds.visible = this.overview;
    this.fog.near = Math.max(1, distance - (this.overview ? width * 0.8 : 11));
    this.fog.far = distance + (this.overview ? width * 0.92 : Math.max(8, (focus?.vision_distance ?? 5) * 1.65));
    const halfHeight = Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2));
    const halfWidth = this.camera.aspect * halfHeight;
    const front = this.overview ? 0 : Math.max(0, distance * 0.56 - 1);
    const visible = (r: number) => {
      const q = this.viewPos.copy(this.position).applyMatrix4(this.camera.matrixWorldInverse);
      const depth = -q.z;
      if (depth < front + r || depth > this.fog.far ||
          Math.abs(q.x) > depth * halfWidth + r * 1.3 ||
          Math.abs(q.y) > depth * halfHeight + r * 1.3) return false;
      // Keep the followed animal observable even when the camera orbits
      // behind a rock. This cutaway affects display only.
      if (focus && depth < distance - r && q.x*q.x + q.y*q.y < (r + 0.26) ** 2) return false;
      return true;
    };
    this.rocks.begin(world.terrain.length);
    this.hazards.begin(world.terrain.length);
    if (this.visibility.terrain) {
      for (const body of world.terrain) {
        locate(this.position, body.position, this.origin, width);
        if (!visible(body.radius)) continue;
        this.direction.setFromAxisAngle(this.axis, body.position[1] * 2.97);
        this.matrix.compose(this.position, this.direction, this.size.setScalar(body.radius));
        const brightness = 0.72 + body.visual.r * 0.24 + body.visual.b;
        this.color.setScalar(brightness);
        (body.terrain_type === 'Mountain' ? this.rocks : this.hazards).add(this.matrix, this.color);
      }
    }
    this.rocks.end();
    this.hazards.end();

    this.sprouts.begin(world.foods.length);
    this.carrion.begin(world.foods.length);
    if (this.visibility.plants) {
      const r = world.food_radius;
      this.size.setScalar(r);
      for (const food of world.foods) {
        locate(this.position, food.position, this.origin, width);
        if (!visible(r)) continue;
        // Stable site orientation, including after regrowth at a new id.
        this.direction.setFromAxisAngle(this.axis, food.position[0] * 5.3);
        this.direction.multiply(this.quat.setFromAxisAngle(CAMERA_AXIS, food.position[2] * 2.7));
        this.matrix.compose(this.position, this.direction, this.size);
        if (food.kind === 'Plant') {
          const { r, g, b } = food.visual;
          this.sprouts.add(this.matrix, this.color.setRGB(0.10 + r, 0.65 * g, 0.17 + b));
        } else this.carrion.add(this.matrix);
      }
    }
    this.sprouts.end();
    this.carrion.end();

    this.organismBodies.begin(world.organisms.length);
    this.eyes.begin(world.organisms.length);
    this.ring.visible = false;
    if (this.cap) this.cap.visible = false;
    this.pickCount = 0;
    this.drawnOrganisms = world.organisms;
    if (this.pickPoints.length < 4 * world.organisms.length) {
      this.pickPoints = new Float32Array(4 * THREE.MathUtils.ceilPowerOfTwo(world.organisms.length));
    }
    if (this.visibility.organisms) {
      const radius = world.organism_radius;
      this.size.setScalar(radius);
      for (let index = 0; index < world.organisms.length; index++) {
        const o = world.organisms[index];
        this.pose(o, width, t);
        const focused = o.id === this.focusedId;
        if (!focused && !visible(radius)) continue;
        this.position.toArray(this.pickPoints, this.pickCount);
        this.pickPoints[this.pickCount + 3] = index;
        this.pickCount += 4;
        const { r, g, b } = o.visual;
        this.color.setRGB(r, g, b).lerp(DAYLIGHT, 0.055);
        if (o.damage_taken_last_turn > 0) this.color.lerp(DAMAGE, 0.65);
        if (o.id === this.hoverId || focused) this.color.lerp(DAYLIGHT, 0.24);
        this.matrix.compose(this.position, this.direction, this.size);
        this.organismBodies.add(this.matrix, this.color);
        if (focused || -this.viewPos.z < 30) this.eyes.add(this.matrix);
        if (focused) {
          this.ring.visible = true;
          this.ring.position.copy(this.position);
          this.ring.quaternion.copy(this.camera.quaternion);
          this.ring.scale.setScalar(radius * 1.38);
          if (this.cap && this.visibility.vision && o.vision_distance > 0) {
            this.cap.visible = true;
            this.cap.position.copy(this.position);
            this.cap.quaternion.copy(this.direction);
            this.cap.scale.setScalar(o.vision_distance);
          }
        }
      }
    }
    this.organismBodies.end();
    this.eyes.end();
  }

  private pick(event: PointerEvent) {
    const snapshot = this.snapshot;
    if (!snapshot || !this.visibility.organisms) return null;
    const rect = this.canvas.getBoundingClientRect();
    this.pointer.set(2 * (event.clientX - rect.left) / rect.width - 1, 1 - 2 * (event.clientY - rect.top) / rect.height);
    this.raycaster.setFromCamera(this.pointer, this.camera);
    let best = Infinity;
    let found = null;
    // Permit a small screen-space pick target even at overview scale.
    const pixel = 2 * Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2)) / rect.height;
    for (let i = 0; i < this.pickCount; i += 4) {
      this.sphere.center.fromArray(this.pickPoints, i);
      const d = this.camera.position.distanceTo(this.sphere.center);
      this.sphere.radius = Math.max(snapshot.organism_radius, 4 * pixel * d);
      const hit = this.raycaster.ray.intersectSphere(this.sphere, this.temp);
      if (!hit) continue;
      const distance = hit.distanceToSquared(this.camera.position);
      if (distance >= best) continue;
      best = distance;
      found = this.drawnOrganisms[this.pickPoints[i + 3]];
    }
    // Live deltas may have removed or inserted organisms since this draw.
    return found ? findOrganism(snapshot, found.id) : null;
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
    this.setHover(this.pick(event)?.id ?? null);
  };

  private onUp = (event: PointerEvent) => {
    const start = this.pointerStart;
    this.pointerStart = null;
    if (start && Math.hypot(event.clientX - start[0], event.clientY - start[1]) < 4) {
      const picked = this.pick(event);
      if (picked || this.focusedId != null) this.options.onPick(picked);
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
    for (const batch of [this.organismBodies, this.eyes, this.sprouts, this.carrion, this.rocks, this.hazards]) {
      batch.dispose();
    }
    if (this.cap) disposeObject(this.cap);
    disposeObject(this.bounds);
    disposeObject(this.ring);
    this.gl.dispose();
  }
}
