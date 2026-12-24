import * as THREE from 'three';

const SEA = new THREE.Color(0x0d2a3c);

export const water = {
  sea: { value: SEA },
  width: { value: 50 },
  center: { value: new THREE.Vector3() },
  focal: { value: 12 },
  sight: { value: 21 },
  whole: { value: 0 },
  clock: { value: 0 },
  pixels: { value: 1000 },
};

export const WATER = `
uniform float width, focal, sight, whole, clock, pixels;
uniform vec3 sea, center;

vec3 nearest(vec3 p) {
  return p - width * round((p - center) / width);
}

float haze(vec3 p) {
  float range = length(p - cameraPosition);
  if (whole > 0.5) return 0.55 * smoothstep(focal - 0.7 * width, focal + 0.9 * width, range);
  vec3 reach = abs(p - center) / (0.5 * width);
  float edge = smoothstep(0.7, 0.98, max(reach.x, max(reach.y, reach.z)));
  return max(edge, smoothstep(focal * 0.9, focal + sight, range));
}
`;

const SPECKS = 1400;

function specks() {
  const seeds = Float32Array.from({ length: SPECKS * 3 }, (_, i) => (Math.sin(i * 127.1 + 311.7) * 43758.5453) % 1);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(seeds, 3));
  const points = new THREE.Points(geometry, new THREE.ShaderMaterial({
    uniforms: water,
    transparent: true,
    depthWrite: false,
    vertexShader: `${WATER}
      varying float alpha;
      void main() {
        vec3 p = position * 32.0 + sin(clock * 0.3 + position.zxy * 40.0) * 0.25;
        p = mod(p - center + 16.0, 32.0) - 16.0 + center;
        alpha = 0.55 * (1.0 - haze(p));
        vec4 view = viewMatrix * vec4(p, 1.0);
        gl_Position = projectionMatrix * view;
        gl_PointSize = clamp((0.022 + 0.03 * abs(position.x)) * pixels / -view.z, 1.0, 7.0);
      }`,
    fragmentShader: `
      uniform vec3 sea;
      varying float alpha;
      void main() {
        float r = length(gl_PointCoord - 0.5);
        gl_FragColor = vec4(sea * 2.6 + 0.03, alpha * smoothstep(0.5, 0.15, r));
        #include <colorspace_fragment>
      }`,
  }));
  points.frustumCulled = false;
  return points;
}

export class Water {
  private readonly specks = specks();

  constructor(private readonly scene: THREE.Scene) {
    scene.background = SEA;
    scene.add(this.specks);
  }

  look(camera: THREE.PerspectiveCamera, center: THREE.Vector3, distance: number, whole: boolean, height: number) {
    water.center.value.copy(center);
    water.focal.value = distance;
    water.whole.value = Number(whole);
    water.pixels.value = height / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
    this.specks.visible = !whole;
  }

  dispose() {
    this.scene.remove(this.specks);
    this.specks.geometry.dispose();
    this.specks.material.dispose();
  }
}
