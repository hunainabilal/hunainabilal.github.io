// pond-water.js
// Top-down pond water for Three.js: a GPU ripple simulation, refraction of a
// pond-floor image, animated caustics and sharp sun glints.
//
// Usage:
//   import { createPond } from './pond-water.js';
//   const pond = createPond({ floor: myFloorCanvas });     // canvas or image, screen-sized
//   addEventListener('pointerdown', e => pond.ripple(e.clientX, e.clientY));
//   pond.setObstacle({ x: 800, y: 420, r: 300 });          // e.g. the petri dish: ripples bounce off it
//
// Everything is in CSS pixels, with y measured from the top of the screen.

import * as THREE from 'three';

const VS = /* glsl */`
varying vec2 vUv;
void main(){ vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }`;

// One step of the wave equation. R = height now, G = height one step ago.
const SIM_FS = /* glsl */`
uniform sampler2D uState; uniform vec2 uTexel; uniform vec4 uDrop; uniform float uDamp; uniform vec4 uMask;
varying vec2 vUv;
void main(){
  vec4 c = texture2D(uState, vUv);
  float n = ( texture2D(uState, vUv + vec2(uTexel.x, 0.)).r + texture2D(uState, vUv - vec2(uTexel.x, 0.)).r
            + texture2D(uState, vUv + vec2(0., uTexel.y)).r + texture2D(uState, vUv - vec2(0., uTexel.y)).r ) * .5 - c.g;
  n *= uDamp;
  if (uDrop.z > 0.) {
    float l = length((vUv - uDrop.xy) * vec2(uMask.w, 1.));
    if (l < uDrop.z) n -= uDrop.w * (.5 + .5 * cos(3.14159265 * l / uDrop.z));
  }
  if (uMask.z > 0. && length((vUv - uMask.xy) * vec2(uMask.w, 1.)) < uMask.z) n = 0.;
  gl_FragColor = vec4(n, c.r, 0., 1.);
}`;

// The water you see: refracted floor, caustics, tint and glints.
const WATER_FS = /* glsl */`
uniform sampler2D uState, uFloor; uniform vec2 uRes, uTexel; uniform float uTime, uHasFloor, uSlope, uCaustics;
uniform vec3 uTint; uniform float uTintMix;
varying vec2 vUv;
vec2 hash2(vec2 p){ p = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3))); return fract(sin(p) * 43758.5453); }
float edge(vec2 p, float t){
  vec2 i = floor(p), f = fract(p); float d1 = 8., d2 = 8.;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
    vec2 g = vec2(float(x), float(y)); vec2 o = hash2(i + g); o = .5 + .42 * sin(t + 6.2831 * o);
    vec2 r = g + o - f; float d = dot(r, r);
    if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) d2 = d;
  }
  return sqrt(d2) - sqrt(d1);
}
float amb(vec2 p, float t){ return .5*sin(p.x*.031+t*.8)*sin(p.y*.027-t*.6) + .35*sin((p.x+p.y)*.043+t*1.1) + .2*sin(p.x*.083-p.y*.061-t*1.4); }
void main(){
  vec2 px = vUv * uRes;
  float t = uTime;
  vec2 sl = vec2(texture2D(uState, vUv + vec2(uTexel.x, 0.)).r - texture2D(uState, vUv - vec2(uTexel.x, 0.)).r,
                 texture2D(uState, vUv + vec2(0., uTexel.y)).r - texture2D(uState, vUv - vec2(0., uTexel.y)).r) * uSlope;
  float a0 = amb(px, t);
  sl += vec2(amb(px + vec2(3., 0.), t) - a0, amb(px + vec2(0., 3.), t) - a0) * 1.6;

  vec2 ruv = clamp(vUv + sl * 16. / uRes, 0., 1.);
  vec3 fl = uHasFloor > .5 ? texture2D(uFloor, ruv).rgb
                           : mix(vec3(.92, .965, .955), vec3(.64, .81, .88), clamp(length(ruv - .5) * 1.3, 0., 1.));

  vec2 cp = (px + sl * 40.) / 120.;
  cp += vec2(sin(cp.y * 1.3 + t * .4), cos(cp.x * 1.1 - t * .35)) * .32;
  float c1 = edge(cp + vec2(t * .05, t * .03), t * .7);
  float c2 = edge(cp * 1.6 + vec2(-t * .04, t * .06) + 3.1, t * .9 + 1.);
  float c = pow(1. - smoothstep(0., .065, c1), 2.) * .75 + pow(1. - smoothstep(0., .05, c2), 2.) * .4;
  c *= .5 + .5 * (.5 + .5 * sin(px.x * .0045 + t * .1) * sin(px.y * .0055 - t * .08));

  vec3 col = fl * (.9 + c * .5 * uCaustics);
  col = mix(col, uTint, uTintMix);
  vec3 n = normalize(vec3(-sl * 1.4, 1.));
  vec3 L = normalize(vec3(-.45, .55, .7));                       // sun from the top-left
  col += pow(max(dot(reflect(-L, n), vec3(0., 0., 1.)), 0.), 120.) * .85;
  col *= 1. + dot(sl, vec2(-.45, .55)) * .5;
  gl_FragColor = vec4(col, 1.);
}`;

export function createPond(opts = {}) {
  const {
    container = document.body,
    floor = null,                 // canvas / image drawn at screen size: sand, pebbles, shadows
    maxDpr = 1.5,
    simScale = 0.2,               // simulation grid = 20% of screen pixels
    damping = 0.985,              // closer to 1 = ripples travel further
    tint = '#c2e8f6', tintMix = 0.26,
    slope = 0.9,                  // how strongly ripples bend the floor
    caustics = 1,                 // 0 turns the light lines off
    rain = true,                  // small random drops every few seconds
    wake = true,                  // faint trail behind the cursor
  } = opts;

  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const renderer = new THREE.WebGLRenderer({ antialias: false });
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;   // shader colours are written as final screen colours
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, maxDpr));
  const el = renderer.domElement;
  Object.assign(el.style, { position: 'fixed', inset: '0', width: '100%', height: '100%', display: 'block', zIndex: '0' });
  container.prepend(el);

  const cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2));
  const scene = new THREE.Scene(); scene.add(quad);

  const simMat = new THREE.ShaderMaterial({
    vertexShader: VS, fragmentShader: SIM_FS,
    uniforms: { uState: { value: null }, uTexel: { value: new THREE.Vector2() }, uDrop: { value: new THREE.Vector4() },
      uDamp: { value: damping }, uMask: { value: new THREE.Vector4(0, 0, -1, 1) } }
  });
  const floorTex = new THREE.Texture();
  const waterMat = new THREE.ShaderMaterial({
    vertexShader: VS, fragmentShader: WATER_FS,
    uniforms: { uState: { value: null }, uFloor: { value: floorTex }, uRes: { value: new THREE.Vector2() }, uTexel: { value: new THREE.Vector2() },
      uTime: { value: 0 }, uHasFloor: { value: 0 }, uSlope: { value: slope }, uCaustics: { value: caustics },
      uTint: { value: new THREE.Vector3(...new THREE.Color(tint).toArray()) }, uTintMix: { value: tintMix } }
  });

  let W = 1, H = 1, A = null, B = null, obstacle = null;
  const drops = [];

  function makeRT(w, h) {
    return new THREE.WebGLRenderTarget(w, h, {
      type: THREE.HalfFloatType, format: THREE.RGBAFormat, depthBuffer: false,
      minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter,
      wrapS: THREE.ClampToEdgeWrapping, wrapT: THREE.ClampToEdgeWrapping
    });
  }
  function clearRT(rt) { renderer.setRenderTarget(rt); renderer.setClearColor(0x000000, 1); renderer.clear(); renderer.setRenderTarget(null); }

  function resize() {
    W = innerWidth; H = innerHeight;
    renderer.setSize(W, H, false);
    const sw = Math.max(64, Math.round(W * simScale)), sh = Math.max(64, Math.round(H * simScale));
    A?.dispose(); B?.dispose();
    A = makeRT(sw, sh); B = makeRT(sw, sh); clearRT(A); clearRT(B);
    simMat.uniforms.uTexel.value.set(1 / sw, 1 / sh);
    waterMat.uniforms.uTexel.value.set(1 / sw, 1 / sh);
    waterMat.uniforms.uRes.value.set(W, H);
    applyObstacle();
  }
  function applyObstacle() {
    const m = simMat.uniforms.uMask.value;
    m.w = W / H;
    if (obstacle) m.set(obstacle.x / W, 1 - obstacle.y / H, obstacle.r / H, W / H);
    else m.z = -1;
  }

  function setFloor(img) {
    floorTex.image = img; floorTex.colorSpace = THREE.NoColorSpace; floorTex.flipY = true;
    floorTex.minFilter = THREE.LinearFilter; floorTex.generateMipmaps = false; floorTex.needsUpdate = true;
    waterMat.uniforms.uHasFloor.value = img ? 1 : 0;
  }
  // x, y in CSS px from the top-left; radius in CSS px
  function ripple(x, y, strength = 9, radius = 24) {
    drops.push(new THREE.Vector4(x / W, 1 - y / H, radius / H, strength * simScale * 5));
  }

  function step() {
    const d = drops.shift();
    simMat.uniforms.uDrop.value.copy(d || new THREE.Vector4());
    simMat.uniforms.uState.value = A.texture;
    quad.material = simMat;
    renderer.setRenderTarget(B); renderer.render(scene, cam);
    const t = A; A = B; B = t;
  }

  let last = performance.now(), nextRain = 2, lx = -1, ly = -1, lastWake = 0;
  function frame(now) {
    const dt = Math.min((now - last) / 1000, .05); last = now;
    if (!reduce) waterMat.uniforms.uTime.value += dt;
    if (rain && !reduce && (nextRain -= dt) < 0) { nextRain = 2.5 + Math.random() * 3; ripple(Math.random() * W, Math.random() * H, 2.5, 14); }
    step(); step();
    waterMat.uniforms.uState.value = A.texture;
    quad.material = waterMat;
    renderer.setRenderTarget(null); renderer.render(scene, cam);
  }

  function onMove(e) {
    if (!wake || reduce) return;
    const now = performance.now();
    if (now - lastWake > 90 && lx >= 0 && Math.hypot(e.clientX - lx, e.clientY - ly) > 6) { ripple(e.clientX, e.clientY, 1.4, 12); lastWake = now; }
    lx = e.clientX; ly = e.clientY;
  }

  resize();
  if (floor) setFloor(floor);
  addEventListener('resize', resize);
  addEventListener('pointermove', onMove);
  renderer.setAnimationLoop(frame);

  return {
    ripple, setFloor,
    setObstacle(o) { obstacle = o; applyObstacle(); },   // { x, y, r } in CSS px, or null
    canvas: el, renderer,
    dispose() {
      renderer.setAnimationLoop(null); removeEventListener('resize', resize); removeEventListener('pointermove', onMove);
      A.dispose(); B.dispose(); simMat.dispose(); waterMat.dispose(); renderer.dispose(); el.remove();
    }
  };
}
