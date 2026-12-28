// Per-frame constants and small helpers shared by every pass.
// Space: metres, +y up. Positions are relative to the camera unless named "world" or "cloud".

struct Frame {
  // Camera basis; `right` and `up` are scaled by the tangent of the half field of view.
  right: vec3f,
  time: f32,
  up: vec3f,
  dt: f32,
  forward: vec3f,
  index: u32,
  prevRight: vec3f,
  altitude: f32,
  prevUp: vec3f,
  exposure: f32,
  prevForward: vec3f,
  // 1 right after a camera cut, then 1/2, 1/3 and so on: the share of an image in the average since.
  reset: f32,
  // Camera translation since last frame.
  motion: vec3f,
  pixelAngle: f32,
  sun: vec3f,
  coverage: f32,
  // Towards the sun, or the moon once that is what lights the scene and casts shadows.
  light: vec3f,
  cirrus: f32,
  // Of that light, before it enters the atmosphere.
  illuminance: vec3f,
  storm: f32,
  moon: vec3f,
  windSpeed: f32,
  // Illuminance of the moon, 0 by day.
  moonlight: vec3f,
  // Rises from 0 to 1 between the last light on the clouds and the end of dusk.
  night: f32,
  // Illuminance of the sun, exaggerated while it is below the horizon.
  sunlight: vec3f,
  // Extinction per kilometre by ozone where there is most of it.
  ozone: vec3f,
  // Directions to the centre and to the pole of the Milky Way, around which the stars are placed.
  galaxy: vec3f,
  galaxyPole: vec3f,
  // A shooting star: direction to its head, its brightness, and the direction to the end of its trace.
  meteor: vec4f,
  meteorTail: vec3f,
  // Strength of noctilucent clouds and of the aurora, both 0 on most nights.
  rare: vec2f,
  // Camera xz in cloud space (wind-relative), wrapped to WORLD_WRAP.
  cloudCamera: vec2f,
  // The same in kilometres and unwrapped, for cirrus, whose rotated fibres do not tile.
  cirrusCamera: vec2f,
  // Wind displacement since last frame.
  cloudMotion: vec3f,
  // Camera xz, wrapped to WORLD_WRAP; used for ocean and terrain lookups.
  worldCamera: vec2f,
  size: vec2f,
  jitter: vec2f,
  cloudSize: vec2f,
  // Centre of the smooth cloud over the nearest high island, relative to the camera, and its radius.
  cap: vec4f,
  // Velocity of the clouds in m/s.
  wind: vec2f,
  // Crater of the nearest volcano: xz relative to the camera, radius of the island, and direction of its
  // first lava flow. The radius is 0 when there is none near.
  volcano: vec4f,
  // Arches of the nearest karst (arches.wgsl): xz of the middle relative to the camera, and the direction
  // through it.
  arches: array<vec4f, 2>,
  // How dense the plume of ash of that volcano is, from 0 to 1.
  ash: f32,
  // The great storm: xz of its centre relative to the camera, the angle it has turned, and
  // its presence: from 0 without one to 1 as it condenses.
  tempest: vec4f,
  // Lightning: where it is, relative to the camera, and its brightness, mostly 0.
  flash: vec4f,
  // The same for up to three places within the great storm that light up in turn.
  glows: array<vec4f, 3>,
  // From there to the end of the channel that glows with it, 0 without one.
  channels: array<vec4f, 3>,
}

var<uniform> frame: Frame;
var linearClamp: sampler;
var linearRepeat: sampler;
// What is on the screen before anything flies in front of it.
var surfaceDistance: texture_2d<f32>;
var resolvedClouds: texture_2d<f32>;
var resolvedDistance: texture_2d<f32>;

const PI = 3.1415927;
// Distance in metres of the near plane of everything that is drawn as triangles.
const NEAR = 0.3;
const EARTH_RADIUS = 6360000.0;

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

/// Screen uv of a camera-relative point as seen by the previous frame; z < 0 when behind it.
fn previousUv(p: vec3f, drift: vec3f) -> vec3f {
  let q = p + frame.motion - drift;
  let z = dot(q, frame.prevForward);
  let x = dot(q, frame.prevRight) / dot(frame.prevRight, frame.prevRight);
  let y = dot(q, frame.prevUp) / dot(frame.prevUp, frame.prevUp);
  return vec3f(vec2f(x, -y) / max(z, 1e-4) * 0.5 + 0.5, z);
}

/// Altitude above sea level of a camera-relative point, accounting for the planet's curvature.
fn altitudeAt(p: vec3f) -> f32 {
  return frame.altitude + p.y + dot(p.xz, p.xz) / (2.0 * EARTH_RADIUS);
}

// Whether rare things may be in view, which slow down every pixel. Mostly replaced with `false`.
const EVERYTHING = true;

/// How present the great storm is, from 0 to 1.
fn tempestPresence() -> f32 { return select(0.0, frame.tempest.w, EVERYTHING); }

/// How much of the sky the great storm hides from a camera-relative point below its anvil.
fn tempestGloom(p: vec3f) -> f32 {
  if (tempestPresence() == 0.0) { return 0.0; }
  let radius = length(p.xz - frame.tempest.xy);
  return tempestPresence() * smoothstep(4800.0, 7500.0, radius) * falloff(32000.0, 62000.0, radius) * falloff(8000.0, 12000.0, frame.altitude + p.y);
}

// Radians per second; mirrored in render/tempest.ts.
const TEMPEST_SPIN = -0.0035;

/// How far cloud at a camera-relative point has moved since the last frame, with the wind or around the
/// great storm.
fn cloudDrift(p: vec3f) -> vec3f {
  let drift = frame.cloudMotion;
  let o = p.xz - frame.tempest.xy;
  if (dot(o, o) > sq(50000.0)) { return drift; }
  return drift + vec3f(-o.y, 0.0, o.x) * TEMPEST_SPIN * frame.dt;
}

/// How hard the great storm blows over the sea, 0 to 1.
fn tempestWind(p: vec3f) -> f32 {
  if (tempestPresence() == 0.0) { return 0.0; }
  let radius = length(p.xz - frame.tempest.xy);
  return tempestPresence() * falloff(24000.0, 48000.0, radius) * mix(0.3, 1.0, smoothstep(4000.0, 6500.0, radius));
}

/// What the great storm leaves of the light from all around: little, and less of the red, which so much
/// water and ice absorb.
fn underTempest(gloom: f32) -> vec3f { return mix(vec3f(1.0), vec3f(0.12, 0.25, 0.2), gloom); }

/// The same for sea, land and aircraft below it, which grey cloud and white foam light from all around.
fn belowTempest(gloom: f32) -> vec3f { return mix(vec3f(1.0), vec3f(0.18, 0.23, 0.21), gloom); }

/// How much of what the sea mirrors from direction `dir` at `p` is cloud of the great storm.
fn tempestAbove(p: vec3f, dir: vec3f) -> f32 {
  if (tempestPresence() == 0.0) { return 0.0; }
  let o = p.xz - frame.tempest.xy;
  let slope = dir.xz / max(dir.y, 0.02);
  // The anvil, and the base.
  let high = length(o + slope * 9500.0);
  let low = length(o + slope * 1000.0);
  var hidden = max(smoothstep(12000.0, 16000.0, high) * falloff(36000.0, 50000.0, high),
    smoothstep(5500.0, 7000.0, low) * falloff(20000.0, 24000.0, low));
  // The wall, where a ray meets it from outside.
  let a = max(dot(dir.xz, dir.xz), 1e-4);
  let b = dot(o, dir.xz);
  let c = dot(o, o) - sq(24000.0);
  let disc = b * b - a * c;
  if (c > 0.0 && b < 0.0 && disc > 0.0) {
    let height = dir.y * (-b - sqrt(disc)) / a;
    hidden = max(hidden, smoothstep(0.0, a * sq(16000.0), disc) * smoothstep(0.02, 0.08, dir.y) * falloff(9000.0, 12000.0, height));
  }
  return tempestPresence() * hidden;
}

/// Brightness of lightning within the great storm at a camera-relative point, by way of the cloud and of
/// clear air.
fn stormGlow(p: vec3f) -> f32 {
  var sum = 0.0;
  for (var i = 0; i < 3; i++) {
    let glow = frame.glows[i];
    if (glow.w <= 0.0) { continue; }
    // Around a point, or along the whole channel where there is one.
    let way = p - glow.xyz;
    let channel = frame.channels[i].xyz;
    let r = length(way - channel * saturate(dot(way, channel) / max(dot(channel, channel), 1.0)));
    sum += glow.w * (exp(-r / 2200.0) / (1.0 + sq(r / 800.0)) + mix(0.003, 0.012, frame.night) / (1.0 + sq(r / 7000.0)));
  }
  return sum * mix(90.0, 1.6, frame.night);
}

/// Distances at which a camera ray crosses the sphere at `height` above sea level.
/// Returns (-1, -1) on a miss. Formulated to stay precise near the surface in f32.
fn intersectShell(dir: vec3f, height: f32) -> vec2f {
  let r = EARTH_RADIUS + frame.altitude;
  let b = dir.y * r;
  let c = (frame.altitude - height) * (2.0 * EARTH_RADIUS + frame.altitude + height);
  let disc = b * b - c;
  if (disc < 0.0) { return vec2f(-1.0); }
  let q = -(b + select(-1.0, 1.0, b >= 0.0) * sqrt(disc));
  let t0 = q;
  let t1 = select(c / q, 0.0, q == 0.0);
  return vec2f(min(t0, t1), max(t0, t1));
}

/// Where the screen shows a camera-relative point.
fn screenUv(p: vec3f) -> vec2f {
  let clip = project(p);
  return saturate(vec2f(clip.x, -clip.y) / clip.w * 0.5 + 0.5);
}

fn texelAt(uv: vec2f) -> vec2u { return vec2u(clamp(uv, vec2f(0.0), vec2f(0.9999)) * frame.size); }

/// Distance to the land or water at a pixel.
fn surfaceAt(uv: vec2f) -> f32 { return textureLoad(surfaceDistance, texelAt(uv), 0).r; }

/// The light and transmittance of the clouds that are nearer than `range`.
fn cloudsBefore(uv: vec2f, range: f32) -> vec4f {
  let hidden = smoothstep(0.93, 1.07, range / textureLoad(resolvedDistance, texelAt(uv), 0).r);
  return mix(vec4f(0.0, 0.0, 0.0, 1.0), textureLoad(resolvedClouds, texelAt(uv), 0), hidden);
}

/// Interleaved gradient noise. Its values at a pixel spread evenly over a few frames in a row, and also
/// over every 16th frame, as the jitter gives most weight to one of its 16 phases there.
fn dither(pixel: vec2f, index: u32) -> f32 {
  let n = fract(52.9829189 * fract(dot(pixel, vec2f(0.06711056, 0.00583715))));
  return fract(n + f32(index % 1024u) * 0.41421356);
}

fn luminance(c: vec3f) -> f32 {
  return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

fn sq(x: f32) -> f32 { return x * x; }

/// A quarter turn from x towards y.
fn turned(v: vec2f) -> vec2f { return vec2f(-v.y, v.x); }

/// Schlick's rise of what a surface mirrors towards grazing angles, from a cosine that rounding may take above 1.
fn schlick(cosine: f32) -> f32 {
  let x = 1.0 - saturate(cosine);
  return sq(sq(x)) * x;
}

/// Four random numbers of 24 bits (PCG4D).
fn scramble(seed: vec4u) -> vec4u {
  var v = seed * 1664525u + 1013904223u;
  v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
  v ^= v >> vec4u(16u);
  v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
  return v >> vec4u(8u);
}

/// The same place on a grid that is turned against the first by whole numbers, so that patterns on both repeat
/// within WORLD_WRAP.
fn turnedGrid(world: vec2f) -> vec2f {
  return vec2f(3.0 * world.x + 4.0 * world.y, 3.0 * world.y - 4.0 * world.x);
}

/// 1 below `start`, easing to 0 at `end`.
fn falloff(start: f32, end: f32, x: f32) -> f32 { return 1.0 - smoothstep(start, end, x); }

/// Catmull-Rom filtering in five taps. It keeps a history from blurring as it is resampled every frame, but
/// undershoots beside bright edges.
fn sampleSharply(image: texture_2d<f32>, uv: vec2f) -> vec4f {
  let size = vec2f(textureDimensions(image));
  let p = uv * size;
  let centre = floor(p - 0.5) + 0.5;
  let f = p - centre;
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2;
  let a = (centre - 1.0) / size;
  let b = (centre + w2 / w12) / size;
  let c = (centre + 2.0) / size;
  let total = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
  return (
    textureSampleLevel(image, linearClamp, vec2f(b.x, a.y), 0.0) * w12.x * w0.y +
    textureSampleLevel(image, linearClamp, vec2f(a.x, b.y), 0.0) * w0.x * w12.y +
    textureSampleLevel(image, linearClamp, b, 0.0) * w12.x * w12.y +
    textureSampleLevel(image, linearClamp, vec2f(c.x, b.y), 0.0) * w3.x * w12.y +
    textureSampleLevel(image, linearClamp, vec2f(b.x, c.y), 0.0) * w12.x * w3.y) / total;
}
