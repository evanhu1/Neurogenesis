import * as THREE from 'three';
import type { WorldSnapshot } from '../types';

export const water = {
  brightness: { value: 1 },
  surface: { value: 80 },
  clarity: { value: 20 },
  width: { value: 80 },
  center: { value: new THREE.Vector3() },
  focal: { value: 24 },
  sight: { value: 34 },
  enclosed: { value: 0 },
  clock: { value: 0 },
  pixels: { value: 1000 },
};

export const WATER = `
uniform float brightness, surface, clarity, width, focal, sight, enclosed, clock, pixels;
uniform vec3 center;

float latitude(float x) {
  return 0.5 - 0.5 * cos(6.2831853 * x / width);
}

vec3 waterAt(vec3 p) {
  float depth = max(surface - p.y, 0.0);
  vec3 sun = vec3(0.045, 0.27, 0.33) * exp(-depth * vec3(0.15, 0.052, 0.034));
  vec3 moon = vec3(0.008, 0.026, 0.066) * exp(-depth * 0.03);
  return brightness * latitude(p.x) * sun + moon + vec3(0.0015, 0.0032, 0.0085);
}

vec3 horizon(vec3 ray) {
  return waterAt(cameraPosition + ray * 26.0);
}

vec3 nearest(vec3 p) {
  vec2 shift = width * round((p.xz - center.xz) / width);
  return vec3(p.x - shift.x, p.y, p.z - shift.y);
}

float haze(vec3 p) {
  float range = length(p - cameraPosition);
  if (enclosed > 0.5) return 0.55 * smoothstep(focal - 0.7 * width, focal + 0.9 * width, range);
  vec2 reach = abs(p.xz - center.xz) / (0.5 * width);
  float edge = smoothstep(0.7, 0.98, max(reach.x, reach.y));
  return max(edge, smoothstep(focal * 0.9, focal + sight, range));
}

vec3 veil(vec3 lit, vec3 p) {
  vec3 murk = enclosed > 0.5 ? waterAt(p) : horizon(normalize(p - cameraPosition));
  return mix(lit, murk, haze(p));
}

float ripples(vec2 p) {
  p += 0.8 * sin(p.yx * 0.7 + clock * vec2(0.31, 0.23));
  float a = sin(p.x * 1.1 + clock * 0.42 + sin(p.y * 0.8));
  float b = sin(p.y * 1.4 - clock * 0.35 + sin(p.x * 0.9));
  float c = sin((p.x + p.y) * 0.8 + clock * 0.27);
  return pow(1.0 - abs(a + b + c) / 3.0, 5.0);
}
`;

const DITHER = `
#include <colorspace_fragment>
gl_FragColor.rgb += (fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5) / 160.0;
`;

function backdrop() {
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 12), new THREE.ShaderMaterial({
    uniforms: water,
    side: THREE.BackSide,
    depthTest: false,
    depthWrite: false,
    vertexShader: `
      varying vec3 ray;
      void main() {
        ray = position;
        gl_Position = projectionMatrix * mat4(mat3(viewMatrix)) * vec4(position, 1.0);
      }`,
    fragmentShader: `${WATER}
      varying vec3 ray;
      float shafts(vec3 r) {
        float sum = 0.0;
        for (int i = 0; i < 7; i++) {
          vec3 p = cameraPosition + r * (4.0 + 5.0 * float(i));
          float depth = surface - p.y;
          if (depth < 0.0) break;
          sum += ripples((p.xz + depth * vec2(0.38, 0.2)) * 0.32) * latitude(p.x) * exp(-depth / clarity);
        }
        return sum / 7.0;
      }
      void main() {
        vec3 r = normalize(ray);
        vec3 tone = horizon(r) + shafts(r) * brightness * vec3(0.05, 0.17, 0.18);
        gl_FragColor = vec4(tone, 1.0);
        ${DITHER}
      }`,
  }));
  mesh.renderOrder = -10;
  mesh.frustumCulled = false;
  return mesh;
}

function surface() {
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2), new THREE.ShaderMaterial({
    uniforms: water,
    side: THREE.DoubleSide,
    transparent: true,
    depthWrite: false,
    vertexShader: `
      varying vec3 place;
      void main() {
        place = (modelMatrix * vec4(position, 1.0)).xyz;
        gl_Position = projectionMatrix * viewMatrix * vec4(place, 1.0);
      }`,
    fragmentShader: `${WATER}
      varying vec3 place;
      void main() {
        float glint = ripples(place.xz * 0.5) + 0.5 * ripples(place.zx * 1.3 + 7.0);
        vec3 tone = waterAt(place) * 1.3 + glint * (brightness * latitude(place.x) * vec3(0.22, 0.42, 0.42) + vec3(0.02, 0.035, 0.05));
        float far = smoothstep(focal * 0.5, focal + sight * 1.6, length(place - cameraPosition));
        float cover = cameraPosition.y > surface || enclosed > 0.5 ? 0.18 : 0.9 * (1.0 - far);
        gl_FragColor = vec4(tone, cover);
        ${DITHER}
      }`,
  }));
  mesh.frustumCulled = false;
  mesh.renderOrder = -5;
  return mesh;
}

function tank() {
  return new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.ShaderMaterial({
    uniforms: water,
    side: THREE.BackSide,
    depthWrite: false,
    vertexShader: `
      varying vec3 place;
      void main() {
        place = (modelMatrix * vec4(position, 1.0)).xyz;
        gl_Position = projectionMatrix * viewMatrix * vec4(place, 1.0);
      }`,
    fragmentShader: `${WATER}
      varying vec3 place;
      void main() {
        gl_FragColor = vec4(waterAt(place), 1.0);
        ${DITHER}
      }`,
  }));
}

const SNOWFLAKES = 1400;

function snow() {
  const seeds = Float32Array.from({ length: SNOWFLAKES * 3 }, (_, i) => (Math.sin(i * 127.1 + 311.7) * 43758.5453) % 1);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(seeds, 3));
  const points = new THREE.Points(geometry, new THREE.ShaderMaterial({
    uniforms: water,
    transparent: true,
    depthWrite: false,
    vertexShader: `${WATER}
      varying float alpha;
      varying vec3 place;
      void main() {
        vec3 p = position * 52.0 - vec3(0.0, clock * 0.22, 0.0) + sin(clock * 0.3 + position.zxy * 40.0) * 0.4;
        p = mod(p - center + 26.0, 52.0) - 26.0 + center;
        place = p;
        alpha = p.y > surface || p.y < 0.0 ? 0.0 : 0.55 * (1.0 - haze(p));
        vec4 view = viewMatrix * vec4(p, 1.0);
        gl_Position = projectionMatrix * view;
        gl_PointSize = clamp((0.035 + 0.05 * abs(position.x)) * pixels / -view.z, 1.0, 7.0);
      }`,
    fragmentShader: `${WATER}
      varying float alpha;
      varying vec3 place;
      void main() {
        float r = length(gl_PointCoord - 0.5);
        gl_FragColor = vec4(waterAt(place) * 2.6 + 0.03, alpha * smoothstep(0.5, 0.15, r));
        #include <colorspace_fragment>
      }`,
  }));
  points.frustumCulled = false;
  return points;
}

export class Water {
  private readonly backdrop = backdrop();
  private readonly surface = surface();
  private readonly tank = tank();
  private readonly snow = snow();

  constructor(private readonly scene: THREE.Scene) {
    this.tank.renderOrder = -10;
    scene.add(this.backdrop, this.surface, this.tank, this.snow);
  }

  fill(world: WorldSnapshot) {
    water.width.value = world.width;
    water.brightness.value = world.sunlight.brightness;
    water.surface.value = world.sunlight.surface;
    water.clarity.value = world.sunlight.clarity;
  }

  look(camera: THREE.PerspectiveCamera, center: THREE.Vector3, distance: number, enclosed: boolean, height: number) {
    const width = water.width.value, depth = water.surface.value;
    water.center.value.copy(center);
    water.focal.value = distance;
    water.enclosed.value = Number(enclosed);
    water.pixels.value = height / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
    this.backdrop.visible = this.snow.visible = !enclosed;
    this.tank.visible = enclosed;
    this.tank.scale.set(width, depth, width);
    this.tank.position.set(width, depth, width).divideScalar(2);
    const place = enclosed ? this.tank.position : camera.position;
    this.surface.position.set(place.x, depth, place.z);
    this.surface.scale.setScalar(enclosed ? width : width * 5);
  }

  dispose() {
    for (const object of [this.backdrop, this.surface, this.tank, this.snow]) {
      this.scene.remove(object);
      object.geometry.dispose();
      object.material.dispose();
    }
  }
}
