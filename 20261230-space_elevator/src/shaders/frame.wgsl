// Per-frame constants and small helpers shared by every pass.
// Space: the site frame (+x east, +y up along the tether, +z south), in metres, and relative to the
// camera unless a name says otherwise. Every pass writes radiance times `frame.exposure`.

struct Frame {
  // Camera basis; `right` and `up` are scaled by the tangent of half the field of view.
  right: vec3f,
  time: f32,
  up: vec3f,
  dt: f32,
  forward: vec3f,
  index: u32,
  prevRight: vec3f,
  exposure: f32,
  prevUp: vec3f,
  prevExposure: f32,
  prevForward: vec3f,
  // The share of a new image in the average: 1 right after a cut, then 1/2, 1/3 and so on.
  reset: f32,
  // How far the camera moved since the last frame.
  motion: vec3f,
  // Radians per pixel of the display in the middle of the image.
  pixelAngle: f32,
  // The foot of the tether, relative to the camera. For the exact height use `altitude`.
  origin: vec3f,
  // Above the sphere, in metres.
  altitude: f32,
  // From the centre of the Earth to the camera.
  zenith: vec3f,
  // Days since the midnight before departure, for what moves slowly.
  days: f32,
  sun: vec3f,
  // Illuminance above the air. In true proportion, that of a full moon is 400,000 times less.
  sunlight: f32,
  moon: vec3f,
  moonlight: f32,
  // The camera, wrapped to 16384 m, for patterns that repeat, such as waves.
  wrapped: vec3f,
  moonRadius: f32,
  // Directions of right ascension 0h, 6h, and the celestial pole.
  vernal: vec3f,
  // 1 while drawing the small panorama that things mirror, without the disc of the sun.
  panorama: f32,
  quarter: vec3f,
  // The size of the backdrop in pixels, and what it is shifted by within one, for the average over time.
  size: vec2f,
  jitter: vec2f,
  displaySize: vec2f,
}

var<uniform> frame: Frame;
var linearClamp: sampler;
var linearRepeat: sampler;

const PI = 3.1415927;
/// Metres.
const EARTH_RADIUS = 6378137.0;
/// Distance of the near plane in metres.
const NEAR = 0.05;
const SUN_RADIUS = 0.00465;

struct FullscreenVarying {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
}

@vertex
fn fullscreen(@builtin(vertex_index) i: u32) -> FullscreenVarying {
  let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return FullscreenVarying(vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), uv);
}

fn viewRay(uv: vec2f) -> vec3f {
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  return normalize(frame.forward + ndc.x * frame.right + ndc.y * frame.up);
}

/// Clip-space position of a camera-relative point, for a depth buffer that runs from 1 at `NEAR` to 0
/// at infinity, which keeps it precise everywhere.
fn project(p: vec3f) -> vec4f {
  return vec4f(dot(p, frame.right) / dot(frame.right, frame.right), dot(p, frame.up) / dot(frame.up, frame.up),
    NEAR, dot(p, frame.forward));
}

/// Where the previous image showed a camera-relative point; z < 0 when behind the camera.
fn previousUv(p: vec3f) -> vec3f {
  let q = p + frame.motion;
  let z = dot(q, frame.prevForward);
  let x = dot(q, frame.prevRight) / dot(frame.prevRight, frame.prevRight);
  let y = dot(q, frame.prevUp) / dot(frame.prevUp, frame.prevUp);
  return vec3f(vec2f(x, -y) / max(z, 1e-9) * 0.5 + 0.5, z);
}

/// Distances in metres at which a ray from the camera crosses the sphere at `height` above the sea, precise near
/// the surface. (-1, -1) for a miss.
fn intersectShell(dir: vec3f, height: f32) -> vec2f {
  let r = EARTH_RADIUS + frame.altitude;
  let b = dot(dir, frame.zenith) * r;
  // Not b² - c, of which little is left far from the Earth.
  let away = dir - frame.zenith * dot(dir, frame.zenith);
  let top = EARTH_RADIUS + height;
  let sine = length(away) * r;
  let disc = (top - sine) * (top + sine);
  if (disc < 0.0) { return vec2f(-1.0); }
  let c = (frame.altitude - height) * (2.0 * EARTH_RADIUS + frame.altitude + height);
  let q = -(b + select(-1.0, 1.0, b >= 0.0) * sqrt(disc));
  let other = select(c / q, 0.0, q == 0.0);
  return vec2f(min(q, other), max(q, other));
}

/// Interleaved gradient noise, spread evenly over the frames as well.
fn dither(pixel: vec2f, index: u32) -> f32 {
  let n = fract(52.9829189 * fract(dot(pixel, vec2f(0.06711056, 0.00583715))));
  return fract(n + f32(index % 1024u) * 0.61803399);
}

fn luminance(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn sq(x: f32) -> f32 { return x * x; }
/// 1 below `start`, easing to 0 at `end`.
fn falloff(start: f32, end: f32, x: f32) -> f32 { return 1.0 - smoothstep(start, end, x); }

/// Schlick's rise of what a surface mirrors towards grazing angles.
fn schlick(cosine: f32) -> f32 {
  let x = 1.0 - saturate(cosine);
  return sq(sq(x)) * x;
}

fn hash21(p: vec2f) -> f32 {
  var q = fract(vec3f(p.xyx) * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}

fn hash31(p: vec3f) -> f32 {
  var q = fract(p * 0.1031);
  q += dot(q, q.zyx + 31.32);
  return fract((q.x + q.y) * q.z);
}

/// Smooth noise in 3D from 0 to 1.
fn valueNoise(p: vec3f) -> f32 {
  let i = floor(p);
  let f = p - i;
  let u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(hash31(i), hash31(i + vec3f(1, 0, 0)), u.x), mix(hash31(i + vec3f(0, 1, 0)), hash31(i + vec3f(1, 1, 0)), u.x), u.y),
    mix(mix(hash31(i + vec3f(0, 0, 1)), hash31(i + vec3f(1, 0, 1)), u.x), mix(hash31(i + vec3f(0, 1, 1)), hash31(i + vec3f(1, 1, 1)), u.x), u.y),
    u.z);
}

/// The square that an octahedron unfolds to, from 0 to 1, for a direction.
fn octahedral(d: vec3f) -> vec2f {
  let p = d.xz / (abs(d.x) + abs(d.y) + abs(d.z));
  let folded = (1.0 - abs(p.yx)) * select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0));
  return select(folded, p, d.y >= 0.0) * 0.5 + 0.5;
}

fn fromOctahedral(uv: vec2f) -> vec3f {
  let p = uv * 2.0 - 1.0;
  let y = 1.0 - abs(p.x) - abs(p.y);
  let folded = (1.0 - abs(p.yx)) * select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0));
  let xz = select(folded, p, y >= 0.0);
  return normalize(vec3f(xz.x, y, xz.y));
}
