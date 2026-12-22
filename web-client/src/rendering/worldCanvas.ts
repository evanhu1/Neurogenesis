import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

type Geometry = THREE.BufferGeometry;
type XYZ = [number, number, number];

const white = new THREE.Color(0xffffff);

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
  const parts: Geometry[] = [tint(body, 0xffffff, 0xd9d7d6)];
  for (const side of [-1, 1]) {
    parts.push(
      tint(new THREE.OctahedronGeometry(1).scale(0.34, 0.06, 0.15)
        .rotateY(side * 0.58).translate(-0.66, 0.01, 0.14 * side), 0xa3a1a0, 0xffffff),
      tint(new THREE.OctahedronGeometry(1).scale(0.41, 0.065, 0.19)
        .rotateY(side * 0.83).translate(-0.12, -0.14, side * 0.55), 0xa3a1a0, 0xffffff),
    );
  }
  parts.push(tint(new THREE.OctahedronGeometry().scale(0.26, 0.27, 0.10)
    .rotateZ(0.54).translate(-0.14, 0.43, 0), 0xa3a1a0, 0xffffff));
  return join(parts);
}

export function organismEyes() {
  const parts: Geometry[] = [];
  for (const side of [-1, 1]) {
    parts.push(
      ovoid([0.17, 0.18, 0.17], [0.55, 0.18, 0.43 * side], 0xf8f6f2),
      ovoid([0.132, 0.142, 0.12], [0.62, 0.20, 0.5 * side], 0x141316),
      ovoid([0.047, 0.047, 0.047], [0.69, 0.263, 0.57 * side], 0xffffff, 5),
    );
  }
  return join(parts);
}

export function sprout() {
  const parts = [tint(new THREE.IcosahedronGeometry(0.35), 0xd6dcc4, 0xf4f2e4)];
  for (let i = 0; i < 5; i++) {
    const angle = i * (2 * Math.PI / 5);
    const leaf = new THREE.OctahedronGeometry()
      .scale(0.33, 0.55, 0.18)
      .translate(0, 0.40, 0);
    parts.push(tint(leaf, 0x6f7f68, 0xe2e8d2)
      .rotateX(i % 2 === 0 ? 1.17 : 1.94)
      .rotateY(angle));
  }
  return join(parts);
}

export function remains() {
  return join([
    tint(new THREE.IcosahedronGeometry(0.78), 0x8a6a52, 0xe0cfae),
    tint(new THREE.OctahedronGeometry().scale(0.80, 0.95, 0.79), 0xa07650, 0xeee0c4),
  ]);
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
      color: 0xf1efec, transparent: true, opacity, depthWrite: false,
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
  for (const phi of [0, Math.PI / 2]) {
    line(Array.from({ length: 65 }, (_, i) => vertex(outer * (i / 32 - 1), phi)), 0.55);
  }
  line([new THREE.Vector3(), vertex(0, 0)], 0.84);
  const shell = new THREE.SphereGeometry(1, 64, 32, 0, Math.PI * 2, 0, outer);
  shell.rotateZ(-Math.PI / 2);
  cap.add(new THREE.Mesh(shell, new THREE.MeshBasicMaterial({
    color: 0xf1efec, transparent: true, opacity: 0.035, side: THREE.DoubleSide, depthWrite: false,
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
