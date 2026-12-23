import * as THREE from 'three';
import { water, WATER } from './water';

const CAPACITY = 1 << 16;
const SPAN = 22;

export class Trails {
  private readonly now = { value: 0 };
  private readonly tail = this.attribute(3);
  private readonly stride = this.attribute(3);
  private readonly ink = this.attribute(4);
  private readonly born = this.attribute(1);
  private readonly mesh: THREE.Mesh<THREE.InstancedBufferGeometry, THREE.ShaderMaterial>;
  private next = 0;
  private filled = 0;

  constructor(private readonly scene: THREE.Scene) {
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0, -1, 0, 1, -1, 0, 1, 1, 0, 0, 1, 0]), 3));
    geometry.setIndex([0, 1, 2, 0, 2, 3]);
    geometry.setAttribute('tail', this.tail);
    geometry.setAttribute('stride', this.stride);
    geometry.setAttribute('ink', this.ink);
    geometry.setAttribute('born', this.born);
    geometry.instanceCount = 0;
    this.mesh = new THREE.Mesh(geometry, new THREE.ShaderMaterial({
      uniforms: { ...water, now: this.now, span: { value: SPAN } },
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      vertexShader: `${WATER}
        attribute vec3 tail, stride;
        attribute vec4 ink;
        attribute float born;
        uniform float now, span;
        varying vec4 tone;
        varying float across;
        void main() {
          float age = now - born;
          float along = position.x * clamp(age + 1.0, 0.0, 1.0);
          float life = 1.0 - (age + 1.0 - along) / span;
          vec3 p = nearest(tail) + stride * along;
          vec3 eye = cameraPosition - p;
          float pixel = length(eye) / pixels;
          float thick = clamp(ink.w * (0.3 + 0.7 * life), 0.8 * pixel, 60.0 * ink.w * pixel);
          p += normalize(cross(stride, eye)) * position.y * thick;
          across = position.y;
          tone = vec4(ink.rgb, 0.85 * life * (1.0 - haze(p)) * smoothstep(0.35, 0.7, length(eye) / focal));
          gl_Position = life <= 0.0 || age < -1.0 ? vec4(2.0, 2.0, 2.0, 1.0) : projectionMatrix * viewMatrix * vec4(p, 1.0);
        }`,
      fragmentShader: `
        varying vec4 tone;
        varying float across;
        void main() {
          gl_FragColor = vec4(tone.rgb, tone.a * (1.0 - across * across));
          #include <colorspace_fragment>
        }`,
    }));
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 2;
    scene.add(this.mesh);
  }

  private attribute(size: number) {
    const attribute = new THREE.InstancedBufferAttribute(new Float32Array(CAPACITY * size), size);
    attribute.setUsage(THREE.DynamicDrawUsage);
    return attribute;
  }

  clear() {
    this.next = this.filled = 0;
  }

  add(from: THREE.Vector3, stride: THREE.Vector3, color: THREE.Color, thickness: number, turn: number) {
    const i = this.next;
    this.tail.setXYZ(i, from.x, from.y, from.z);
    this.stride.setXYZ(i, stride.x, stride.y, stride.z);
    this.ink.setXYZW(i, color.r, color.g, color.b, thickness);
    this.born.setX(i, turn);
    this.next = (i + 1) % CAPACITY;
    this.filled = Math.min(CAPACITY, this.filled + 1);
  }

  commit(start: number) {
    const spans = this.next >= start ? [[start, this.next]] : [[start, CAPACITY], [0, this.next]];
    for (const attribute of [this.tail, this.stride, this.ink, this.born]) {
      const size = attribute.itemSize;
      for (const [from, to] of spans) attribute.addUpdateRange(from * size, (to - from) * size);
      attribute.needsUpdate = true;
    }
  }

  get cursor() {
    return this.next;
  }

  show(now: number, visible: boolean) {
    this.now.value = now;
    this.mesh.visible = visible;
    this.mesh.geometry.instanceCount = this.filled;
  }

  dispose() {
    this.scene.remove(this.mesh);
    this.mesh.geometry.dispose();
    this.mesh.material.dispose();
  }
}
