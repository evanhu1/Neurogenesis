import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { water, WATER } from './water';

type Geometry = THREE.BufferGeometry;
type XYZ = [number, number, number];

function tint(geometry: Geometry, shade: number): Geometry {
  const count = geometry.getAttribute('position').count;
  geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(count * 3).fill(shade), 3));
  return geometry;
}

function join(parts: Geometry[]): Geometry {
  const shapes = parts.map((part) => {
    const g = part.index ? part.toNonIndexed() : part;
    g.deleteAttribute('uv');
    return g;
  });
  const result = mergeGeometries(shapes);
  for (const part of shapes) part.dispose();
  return result;
}

function spindle(tail: number, head: number, girth: (t: number) => number) {
  const profile = Array.from({ length: 15 }, (_, i) => {
    const t = i / 14;
    return new THREE.Vector2(Math.max(0.001, girth(t)), tail + (head - tail) * t);
  });
  return new THREE.LatheGeometry(profile, 12).rotateZ(-Math.PI / 2);
}

function feeler(points: XYZ[], radius: number) {
  const curve = new THREE.CatmullRomCurve3(points.map((p) => new THREE.Vector3(...p)));
  return new THREE.TubeGeometry(curve, 7, radius, 4);
}

function blade(size: XYZ, center: XYZ, sweep: number) {
  return new THREE.OctahedronGeometry(1).scale(...size).rotateY(sweep).translate(...center);
}

export function grazer() {
  const parts = [
    tint(spindle(-1.05, 1.15, (t) => 0.72 * Math.sin(Math.PI * t ** 0.8) ** 0.7), 1),
    tint(spindle(-1.9, -0.8, (t) => 0.05 + 0.15 * t), 0.8),
    tint(new THREE.SphereGeometry(0.13, 8, 6).translate(0.82, 0.34, 0), 0.05),
  ];
  for (const side of [-1, 1]) {
    parts.push(
      tint(feeler([[0.85, 0.1, 0.25 * side], [0.75, 0.2, 1.1 * side], [0.2, 0.22, 1.85 * side], [-0.55, 0.12, 2.2 * side]], 0.045), 1.25),
      tint(blade([0.42, 0.03, 0.12], [-2.05, 0, 0.2 * side], 0.5 * side), 1.1),
      tint(feeler([[0.35, -0.55, 0.2 * side], [0.05, -0.95, 0.35 * side], [-0.4, -1.05, 0.4 * side]], 0.04), 0.9),
    );
  }
  return join(parts);
}

export function hunter() {
  const parts = [
    tint(spindle(-2.1, 1.9, (t) => 0.46 * Math.sin(Math.PI * t ** 0.72) ** 0.8 + 0.02), 1),
    tint(new THREE.SphereGeometry(0.1, 8, 6).translate(1.35, 0.26, 0.2), 0.05),
    tint(new THREE.SphereGeometry(0.1, 8, 6).translate(1.35, 0.26, -0.2), 0.05),
    tint(new THREE.OctahedronGeometry(1).scale(0.5, 0.42, 0.04).rotateZ(0.5).translate(-0.2, 0.52, 0), 0.75),
  ];
  for (const side of [-1, 1]) {
    parts.push(
      tint(blade([0.75, 0.04, 0.36], [0.15, 0, 0.5 * side], 0.5 * side), 0.75),
      tint(blade([0.8, 0.04, 0.24], [-2.35, 0, 0.36 * side], 0.62 * side), 0.8),
      tint(feeler([[1.55, -0.05, 0.2 * side], [2.0, -0.1, 0.42 * side], [2.45, -0.08, 0.16 * side]], 0.05), 1.4),
    );
  }
  return join(parts);
}

export function plankton() {
  const cells: Geometry[] = [tint(new THREE.IcosahedronGeometry(0.62, 1), 0.85)];
  for (let i = 0; i < 9; i++) {
    const y = 1 - (2 * (i + 0.5)) / 9;
    const ring = Math.sqrt(1 - y * y);
    const angle = i * 2.39996;
    cells.push(tint(new THREE.IcosahedronGeometry(0.36, 1)
      .translate(0.72 * ring * Math.cos(angle), 0.72 * y, 0.72 * ring * Math.sin(angle)), 0.9 + 0.35 * (i % 3) / 2));
  }
  return join(cells);
}

export function remains() {
  return join([
    tint(new THREE.IcosahedronGeometry(0.75).scale(1.2, 0.6, 0.9), 0.9),
    tint(new THREE.OctahedronGeometry().scale(1.1, 0.35, 0.6).rotateY(1.1), 0.7),
    tint(new THREE.OctahedronGeometry().scale(0.5, 0.9, 0.4).rotateZ(0.7), 1.1),
  ]);
}

export function chimney() {
  const parts: Geometry[] = [tint(new THREE.ConeGeometry(1.5, 0.7, 9).translate(0, 0.3, 0), 0.7)];
  const stacks: XYZ[] = [[0, 1.7, 0], [0.75, 1.1, 0.3], [-0.55, 1.3, 0.6], [-0.2, 0.9, -0.8], [0.5, 0.7, -0.6]];
  for (const [x, height, z] of stacks) {
    parts.push(
      tint(new THREE.CylinderGeometry(0.16, 0.36, height, 7).translate(x, 0.4 + height / 2, z), 0.8),
      tint(new THREE.CylinderGeometry(0.2, 0.15, 0.14, 7).translate(x, 0.45 + height, z), 3.2),
    );
  }
  return join(parts);
}

export function arrow() {
  return join([
    tint(new THREE.CylinderGeometry(0.05, 0.05, 0.8, 8).rotateZ(-Math.PI / 2).translate(0.4, 0, 0), 1),
    tint(new THREE.ConeGeometry(0.17, 0.3, 12).rotateZ(-Math.PI / 2).translate(0.85, 0, 0), 1),
  ]);
}

export function skin(glow: number) {
  return new THREE.ShaderMaterial({
    uniforms: { ...water, glow: { value: glow } },
    vertexColors: true,
    side: THREE.DoubleSide,
    vertexShader: `${WATER}
      attribute vec2 motion;
      varying vec3 tone, outward, place;
      void main() {
        vec3 p = position;
        float rear = clamp(0.5 - p.x, 0.0, 3.0);
        p.z += sin(motion.x + p.x * 1.5) * motion.y * rear * 0.28;
        vec4 at = instanceMatrix * vec4(p, 1.0);
        place = at.xyz;
        outward = mat3(instanceMatrix) * normal;
        tone = instanceColor * color;
        gl_Position = projectionMatrix * viewMatrix * at;
      }`,
    fragmentShader: `${WATER}
      uniform float glow;
      varying vec3 tone, outward, place;
      void main() {
        vec3 n = normalize(gl_FrontFacing ? outward : -outward);
        vec3 eye = normalize(cameraPosition - place);
        float daylight = brightness * latitude(place.x) * exp(min(place.y - surface, 0.0) / clarity);
        float sky = 0.5 + 0.5 * n.y;
        float rim = pow(1.0 - clamp(dot(n, eye), 0.0, 1.0), 2.2);
        vec3 lit = tone * (glow + 0.34 * sky + 0.6 * daylight * sky + 0.75 * rim);
        gl_FragColor = vec4(veil(lit, place), 1.0);
        #include <colorspace_fragment>
      }`,
  });
}

export function calls() {
  return new THREE.ShaderMaterial({
    uniforms: water,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    vertexShader: `${WATER}
      attribute vec2 motion;
      varying vec3 tone;
      varying vec2 across;
      varying float girth;
      void main() {
        float age = fract(motion.x + 0.4 * clock);
        float reach = motion.y * age;
        vec4 at = viewMatrix * instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0);
        across = position.xy;
        girth = min(0.4, max(0.03, 1.2 * -at.z / pixels) / reach);
        tone = 0.45 * instanceColor * pow(1.0 - age, 1.5) * (1.0 - haze((instanceMatrix * vec4(0.0, 0.0, 0.0, 1.0)).xyz));
        gl_Position = projectionMatrix * (at + vec4(position.xy * reach, 0.0, 0.0));
      }`,
    fragmentShader: `
      varying vec3 tone;
      varying vec2 across;
      varying float girth;
      void main() {
        float ring = max(0.0, 1.0 - abs(length(across) - 1.0 + girth) / girth);
        gl_FragColor = vec4(tone * ring, 1.0);
        #include <colorspace_fragment>
      }`,
  });
}

export class Batch {
  private mesh: THREE.InstancedMesh;
  private motion!: THREE.InstancedBufferAttribute;
  private count = 0;

  constructor(
    private readonly scene: THREE.Scene,
    private readonly geometry: Geometry,
    private readonly material: THREE.Material,
  ) {
    this.mesh = this.allocate(128);
  }

  private allocate(capacity: number) {
    const mesh = new THREE.InstancedMesh(this.geometry, this.material, capacity);
    this.motion = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 2), 2);
    this.motion.setUsage(THREE.DynamicDrawUsage);
    this.geometry.setAttribute('motion', this.motion);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 3), 3);
    mesh.instanceColor.setUsage(THREE.DynamicDrawUsage);
    mesh.frustumCulled = false;
    mesh.count = 0;
    this.scene.add(mesh);
    return mesh;
  }

  begin(capacity: number) {
    if (capacity > this.mesh.instanceMatrix.count) {
      this.scene.remove(this.mesh);
      this.mesh.dispose();
      this.mesh = this.allocate(THREE.MathUtils.ceilPowerOfTwo(capacity));
    }
    this.count = 0;
  }

  add(matrix: THREE.Matrix4, color: THREE.Color, phase = 0, beat = 0) {
    this.mesh.setMatrixAt(this.count, matrix);
    this.mesh.setColorAt(this.count, color);
    this.motion.setXY(this.count, phase, beat);
    this.count++;
  }

  end() {
    this.mesh.count = this.count;
    this.mesh.visible = this.count > 0;
    this.mesh.instanceMatrix.needsUpdate = true;
    this.mesh.instanceColor!.needsUpdate = true;
    this.motion.needsUpdate = true;
  }

  dispose() {
    this.scene.remove(this.mesh);
    this.mesh.dispose();
    this.geometry.dispose();
    this.material.dispose();
  }
}
