// Geometry is in units of the physical collision radius. The simulation and
// renderer use the same body frame (+X nose, +Y dorsal, +Z right).
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

type Geometry = THREE.BufferGeometry;
type XYZ = [number, number, number];
export type RenderVisibility = {
  organisms: boolean;
  plants: boolean;
  terrain: boolean;
  vision: boolean;
};

const white = new THREE.Color(0xffffff);

// Bake individual parts into one geometry per instance batch. Vertex colors
// give the body a light belly and the leaves and spines contrasting tips.
function tint(geometry: Geometry, lower: number, upper = lower): Geometry {
  const positions = geometry.getAttribute('position');
  const colors = new Float32Array(positions.count * 3);
  const base = new THREE.Color(lower);
  const tip = new THREE.Color(upper);
  const color = new THREE.Color();
  geometry.computeBoundingBox();
  const { min, max } = geometry.boundingBox!;
  for (let i = 0; i < positions.count; i++) {
    const amount = (positions.getY(i) - min.y) / (max.y - min.y || 1);
    color.lerpColors(base, tip, amount).toArray(colors, i * 3);
  }
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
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

function ovoid(size: XYZ, center: XYZ, color: number, segments = 8) {
  const shape = new THREE.SphereGeometry(1, segments, Math.max(4, segments / 2));
  return tint(shape.scale(...size).translate(...center), color);
}

export function organismBody() {
  const body = new THREE.SphereGeometry(1, 14, 10).rotateZ(-Math.PI / 2);
  const pos = body.getAttribute('position');
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const width = 0.57 + 0.24 * x;
    pos.setXYZ(i, 0.12 + x * 0.81, pos.getY(i) * width, pos.getZ(i) * width);
  }
  body.computeVertexNormals();
  const parts: Geometry[] = [tint(body, 0xffffff, 0xc4dcee)];
  for (const side of [-1, 1]) {
    // Twin tail lobes and swept pectorals, all inside the unit envelope.
    parts.push(
      tint(new THREE.OctahedronGeometry(1).scale(0.34, 0.06, 0.15)
        .rotateY(side * 0.58).translate(-0.66, 0.01, 0.14 * side), 0x88aac1, 0xf7ffff),
      tint(new THREE.OctahedronGeometry(1).scale(0.41, 0.065, 0.19)
        .rotateY(side * 0.83).translate(-0.12, -0.14, side * 0.55), 0x86b1be, 0xffffff),
    );
  }
  parts.push(tint(new THREE.OctahedronGeometry().scale(0.26, 0.27, 0.10)
    .rotateZ(0.54).translate(-0.14, 0.43, 0), 0x82a2ba, 0xffffff));
  return join(parts);
}

export function organismEyes() {
  const parts: Geometry[] = [];
  for (const side of [-1, 1]) {
    parts.push(
      ovoid([0.17, 0.18, 0.17], [0.55, 0.18, 0.43 * side], 0xfff9da),
      ovoid([0.132, 0.142, 0.12], [0.62, 0.20, 0.5 * side], 0x061728),
      ovoid([0.047, 0.047, 0.047], [0.69, 0.263, 0.57 * side], 0xffffff, 5),
    );
  }
  return join(parts);
}

export function sprout() {
  const parts = [tint(new THREE.IcosahedronGeometry(0.35), 0xb6ef91, 0xffffcf)];
  for (let i = 0; i < 5; i++) {
    const angle = i * (2 * Math.PI / 5);
    const leaf = new THREE.OctahedronGeometry()
      .scale(0.33, 0.55, 0.18)
      .translate(0, 0.40, 0);
    parts.push(tint(leaf, 0x388275, 0xe6ffc2)
      .rotateX(i % 2 === 0 ? 1.17 : 1.94)
      .rotateY(angle));
  }
  return join(parts);
}

export function remains() {
  return join([
    tint(new THREE.IcosahedronGeometry(0.78), 0x995836, 0xffdf9a),
    tint(new THREE.OctahedronGeometry().scale(0.80, 0.95, 0.79), 0xc26a28, 0xfff2ca),
  ]);
}

export function outcrop() {
  // Keep the outline close to the actual solid sphere. Flat normals reveal
  // overlapping surfaces and give the large rocks a distinct silhouette.
  const g = new THREE.IcosahedronGeometry(1, 2);
  const vertices = g.getAttribute('position');
  const v = new THREE.Vector3();
  for (let i = 0; i < vertices.count; i++) {
    v.fromBufferAttribute(vertices, i);
    v.multiplyScalar(0.975 + 0.025 * Math.cos(v.x * 12 + v.y * 8 - v.z * 5));
    vertices.setXYZ(i, v.x, v.y, v.z);
  }
  g.computeVertexNormals();
  return tint(g, 0x15233a, 0x536b88);
}

export function urchin() {
  const parts = [tint(new THREE.IcosahedronGeometry(0.42), 0x5e213f, 0xe65758)];
  const vertices = new THREE.IcosahedronGeometry(1).getAttribute('position');
  const seen = new Set<string>();
  const v = new THREE.Vector3();
  const up = new THREE.Vector3(0, 1, 0);
  for (let i = 0; i < vertices.count; i++) {
    v.fromBufferAttribute(vertices, i);
    const key = v.toArray().join(',');
    if (seen.has(key)) continue;
    seen.add(key);
    const spike = tint(new THREE.ConeGeometry(0.155, 0.84, 5, 1, true), 0x8a2548, 0xff9869);
    spike.translate(0, 0.58, 0).applyQuaternion(new THREE.Quaternion().setFromUnitVectors(up, v));
    parts.push(spike);
  }
  return join(parts);
}

export class Batch {
  private mesh: THREE.InstancedMesh;
  private count = 0;
  constructor(
    private scene: THREE.Scene,
    private geometry: Geometry,
    private material: THREE.Material,
  ) {
    this.mesh = this.allocate(128);
  }

  private allocate(capacity: number) {
    const mesh = new THREE.InstancedMesh(this.geometry, this.material, capacity);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.frustumCulled = false; // Visibility is resolved per instance.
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

  add(matrix: THREE.Matrix4, color = white) {
    this.mesh.setMatrixAt(this.count, matrix);
    this.mesh.setColorAt(this.count, color);
    this.count++;
  }

  end() {
    this.mesh.count = this.count;
    this.mesh.visible = this.count > 0;
    this.mesh.instanceMatrix.needsUpdate = true;
    if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true;
  }

  dispose() {
    this.scene.remove(this.mesh);
    this.mesh.dispose();
    this.geometry.dispose();
    this.material.dispose();
  }
}

// Surface of a spherical sector in body coordinates. The meridians run
// along sector boundaries, halfway between adjacent peripheral receptors.
export function visionCap(halfAngle: number, fovea: number) {
  const outer = THREE.MathUtils.degToRad(halfAngle);
  const inner = THREE.MathUtils.degToRad(fovea);
  const cap = new THREE.Group();
  const vertex = (theta: number, phi: number) => new THREE.Vector3(
    Math.cos(theta), Math.sin(theta) * Math.sin(phi), Math.sin(theta) * Math.cos(phi),
  );
  const line = (points: THREE.Vector3[], opacity: number) => {
    const geometry = new THREE.BufferGeometry().setFromPoints(points);
    const material = new THREE.LineBasicMaterial({
      color: 0x87fff4, transparent: true, opacity, depthWrite: false,
    });
    cap.add(new THREE.Line(geometry, material));
  };
  for (const theta of [outer, inner]) {
    line(Array.from({ length: 97 }, (_, i) => vertex(theta, Math.PI * i / 48)), 0.8);
  }
  for (let i = 0; i < 8; i++) {
    const phi = Math.PI * (i + 0.5) / 4;
    line(Array.from({ length: 25 }, (_, j) => vertex(inner + (outer - inner) * j / 24, phi)), 0.45);
    line([new THREE.Vector3(), vertex(outer, phi)], 0.23);
  }
  // Cross-sections in the local yaw and pitch planes show the continuous
  // field of view through the centre of the fovea.
  for (const phi of [0, Math.PI / 2]) {
    line(Array.from({ length: 65 }, (_, i) => vertex(outer * (i / 32 - 1), phi)), 0.55);
  }
  line([new THREE.Vector3(), vertex(0, 0)], 0.84);
  // The polar axis of SphereGeometry is +Y, rotate to the organism's +X.
  const shell = new THREE.SphereGeometry(1, 64, 32, 0, Math.PI * 2, 0, outer);
  shell.rotateZ(-Math.PI / 2);
  cap.add(new THREE.Mesh(shell, new THREE.MeshBasicMaterial({
    color: 0x58f6da, transparent: true, opacity: 0.063, side: THREE.DoubleSide, depthWrite: false,
  })));
  return cap;
}

export function disposeObject(group: THREE.Object3D) {
  group.removeFromParent();
  group.traverse((child) => {
    if (child instanceof THREE.Mesh || child instanceof THREE.Line) {
      child.geometry.dispose();
      child.material.dispose();
    }
  });
}
