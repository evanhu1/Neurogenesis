import * as THREE from 'three';
import type { Position } from '../types';
import { Batch, chimney, skin } from './creatures';
import { water, WATER } from './water';

const PUFFS = 90;
const ROCK = new THREE.Color(0x6b4a3a);
const UP = new THREE.Quaternion();
const SIZE = new THREE.Vector3(1.5, 1.5, 1.5);

function smoke() {
  return new THREE.ShaderMaterial({
    uniforms: water,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    vertexShader: `${WATER}
      attribute vec3 seed;
      varying float alpha, heat;
      void main() {
        float climb = fract(seed.x + clock * (0.05 + 0.04 * seed.y));
        float sway = 6.2832 * seed.z + climb * 5.0 + clock * 0.4;
        vec3 p = nearest(position);
        p.y += 1.6 + 13.0 * climb;
        p.xz += (0.15 + 2.6 * climb * climb) * vec2(sin(sway), cos(sway * 0.83));
        heat = 1.0 - climb;
        alpha = 0.34 * heat * smoothstep(0.0, 0.08, climb) * (1.0 - haze(p));
        vec4 view = viewMatrix * vec4(p, 1.0);
        gl_Position = projectionMatrix * view;
        gl_PointSize = clamp((0.5 + 2.2 * climb) * pixels / -view.z, 1.0, 180.0);
      }`,
    fragmentShader: `
      varying float alpha, heat;
      void main() {
        float r = length(gl_PointCoord - 0.5);
        vec3 tone = mix(vec3(0.10, 0.16, 0.20), vec3(0.95, 0.42, 0.14), pow(heat, 5.0));
        gl_FragColor = vec4(tone, alpha * smoothstep(0.5, 0.0, r));
        #include <colorspace_fragment>
      }`,
  });
}

export class Vents {
  private readonly rocks: Batch;
  private readonly plumes = new THREE.Points(new THREE.BufferGeometry(), smoke());
  private places: THREE.Vector3[] = [];

  constructor(private readonly scene: THREE.Scene) {
    this.rocks = new Batch(scene, chimney(), skin(0.2));
    this.plumes.frustumCulled = false;
    this.plumes.renderOrder = 1;
    scene.add(this.plumes);
  }

  open(vents: Position[]) {
    this.places = vents.map((vent) => new THREE.Vector3(vent[0], 0, vent[2]));
    const origins = this.places.flatMap((place) => Array.from({ length: PUFFS }, () => place.toArray()).flat());
    const seeds = Float32Array.from({ length: origins.length }, (_, i) => Math.abs(Math.sin(i * 91.7 + 13.1) * 9173.3) % 1);
    const { geometry } = this.plumes;
    geometry.dispose();
    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(origins), 3));
    geometry.setAttribute('seed', new THREE.BufferAttribute(seeds, 3));
    this.plumes.visible = this.places.length > 0;
  }

  draw(near: (place: THREE.Vector3) => THREE.Vector3) {
    const matrix = new THREE.Matrix4();
    this.rocks.begin(this.places.length);
    for (const place of this.places) this.rocks.add(matrix.compose(near(place), UP, SIZE), ROCK);
    this.rocks.end();
  }

  dispose() {
    this.rocks.dispose();
    this.scene.remove(this.plumes);
    this.plumes.geometry.dispose();
    this.plumes.material.dispose();
  }
}
