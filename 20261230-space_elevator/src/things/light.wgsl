// What all things share: the light that falls on them and how surfaces return it.

struct Scene {
  // Towards the sun, or the moon while the Earth hides the sun, and whether it is the moon.
  light: vec3f,
  moonlit: f32,
  // Axes of the shadow maps.
  shadowRight: vec3f,
  shadowUp: vec3f,
  // Which of the maps is being drawn.
  casting: f32,
  // The squares that they cover, a wide one and one for what is close: the middle relative to the camera, half the width.
  shadowSquares: array<vec4f, 2>,
  // The middle of the floor of the climber's lounge, relative to the camera.
  climber: vec3f,
  // Brightness of lamps relative to the usual one.
  lamps: f32,
  inside: f32,
  // Height of the camera above the sea, wrapped to 6400 m, for marks on the ribbon.
  height: f32,
  // Metres per second between the ribbon and the camera.
  passing: f32,
  // Heights at which the ribbon begins and ends, relative to the camera.
  ribbonFrom: f32,
  ribbonTo: f32,
  // Elevation of the spine at the root in radians, how folded, twist towards the sun, curvature.
  petals: array<vec4f, 8>,
  // For the petals that are drawn: where their climber is.
  flower: vec3f,
  // How far the lamps of the port are up; they are down by day.
  portLamps: f32,
  // How much larger they are than those of a climber, and the entry of `thingLight` that they are in.
  flowerScale: f32,
  flowerThing: f32,
  // From 0 to 1 while the climber comes to rest among the lamps of the station.
  docking: f32,
  // How much breath there is on the pane before the child, in the first night.
  breath: f32,
}

var<uniform> scene: Scene;
var sunShadow: texture_depth_2d_array;
var shadowSampler: sampler_comparison;
/// Light of the sun or moon at each thing, then, for each, light of the air before it and the distance of that, and
/// then what this air lets through. At last the light from above and from below, the same for all.
var<storage, read> thingLight: array<vec4f>;
const THINGS = 8u;
fn lightFromAbove() -> vec3f { return thingLight[3u * THINGS].rgb; }
fn lightFromBelow() -> vec3f { return thingLight[3u * THINGS + 1u].rgb; }

/// Height of the sea around a place, relative to the camera. As in sim/earth.ts, it curves away from the foot of the ribbon.
fn seaBelow(p: vec3f) -> f32 {
  let away = p.xz - frame.origin.xz;
  return frame.origin.y - dot(away, away) / (2.0 * EARTH_RADIUS);
}

/// Air between the camera and a point of a thing: the way through it is computed once for each thing, and scaled.
fn airNear(p: vec3f, thing: u32) -> Air {
  let distance = length(p);
  let before = thingLight[THINGS + thing];
  if (distance > max(before.w * 2.0, 4000.0)) { return airBefore(p); }
  let share = distance / before.w;
  return Air(before.rgb * share, pow(thingLight[2u * THINGS + thing].rgb, vec3f(share)));
}

/// Random numbers; green has those of red, 37 to the right and 17 down.
var noiseMap: texture_2d<f32>;
const NOISE_SIZE = 256.0;

/// Smooth noise in 3D from 0 to 1, as `valueNoise`, but from a single look at a texture.
fn noise3(p: vec3f) -> f32 {
  let i = floor(p);
  let f = p - i;
  let u = f * f * (3.0 - 2.0 * f);
  let at = i.xy + vec2f(37.0, 17.0) * i.z + u.xy + 0.5;
  let layers = textureSampleLevel(noiseMap, linearRepeat, at / NOISE_SIZE, 0.0).rg;
  return mix(layers.x, layers.y, u.z);
}

const LAMP = vec3f(1.0, 0.56, 0.235);
/// Pixels along a side of the shadow maps.
fn shadowSize() -> f32 { return f32(textureDimensions(sunShadow).x); }
/// Metres along the light that one reaches.
const SHADOW_DEPTH = 1200.0;
const LAMP_RANGE = 4.0;

/// Radiance of white paper in the light of lamps. Lamps are dimmed as eyes get used to the dark, but not quite as
/// much, so that they look brighter by night.
fn lampLevel() -> f32 { return scene.lamps * 0.42 * pow(frame.exposure, -0.86); }

fn shadowPosition(p: vec3f, map: i32) -> vec3f {
  let square = scene.shadowSquares[map];
  let q = p - square.xyz;
  return vec3f(vec2f(dot(q, scene.shadowRight), dot(q, scene.shadowUp)) / square.w, 0.5 + dot(q, scene.light) / SHADOW_DEPTH);
}

/// Where a point is drawn in the map in turn. What is before or behind its depth range casts a shadow all the same.
fn castAt(p: vec3f) -> vec4f {
  let s = shadowPosition(p, i32(scene.casting));
  return vec4f(s.xy, clamp(s.z, 0.0, 1.0), 1.0);
}
@fragment fn shadowFragment() {}

/// Where the closest map that has a point has it, and which one that is. Below zero if none has.
fn shadowPlace(p: vec3f, normal: vec3f, spread: f32) -> vec4f {
  for (var map = 1; map >= 0; map--) {
    let texel = 2.0 * scene.shadowSquares[map].w / shadowSize();
    let s = shadowPosition(p + normal * texel * spread + scene.light * texel * 1.5, map);
    if (all(abs(s.xy) < vec2f(0.985)) && s.z < 0.999) { return vec4f(s.xy * vec2f(0.5, -0.5) + 0.5, s.z, f32(map)); }
  }
  return vec4f(-1.0);
}

/// The share of the sun that reaches a point.
fn shadowAt(p: vec3f, normal: vec3f) -> f32 {
  let s = shadowPlace(p, normal, 2.2);
  if (s.w < 0.0) { return 1.0; }
  // Four looks between pixels weigh 3 by 3 of them.
  let o = 0.62 / shadowSize();
  let map = i32(s.w);
  return 0.25 * (textureSampleCompareLevel(sunShadow, shadowSampler, s.xy + vec2f(-o, -o), map, s.z) +
    textureSampleCompareLevel(sunShadow, shadowSampler, s.xy + vec2f(o, -o), map, s.z) +
    textureSampleCompareLevel(sunShadow, shadowSampler, s.xy + vec2f(-o, o), map, s.z) +
    textureSampleCompareLevel(sunShadow, shadowSampler, s.xy + vec2f(o, o), map, s.z));
}

/// The same, with an edge as soft as `spread` pixels of the map. The looks are so close to each other that a thin thing
/// casts one blurred line, and not a line for each of them.
fn softShadowAt(p: vec3f, normal: vec3f, spread: f32) -> f32 {
  let s = shadowPlace(p, normal, 1.05 + spread);
  if (s.w < 0.0) { return 1.0; }
  let size = shadowSize();
  var sum = 0.0;
  for (var i = 0; i < 16; i++) {
    let o = (vec2f(f32(i % 4), f32(i / 4)) - 1.5) / 1.5;
    sum += textureSampleCompareLevel(sunShadow, shadowSampler, s.xy + o * spread / size, i32(s.w), s.z) * (1.5 - abs(o.x)) * (1.5 - abs(o.y));
  }
  return sum / 11.111;
}

struct Surface {
  albedo: vec3f,
  rough: f32,
  // What it mirrors when seen straight on.
  mirror: vec3f,
  normal: vec3f,
  glow: vec3f,
}

fn ggx(cosine: f32, a: f32) -> f32 { return a * a / (PI * sq(cosine * cosine * (a * a - 1.0) + 1.0)); }

/// Radiance per illuminance, times the cosine, of what a surface mirrors from the sun.
fn highlight(s: Surface, n: vec3f, v: vec3f, l: vec3f) -> vec3f {
  let h = normalize(v + l);
  let nl = max(dot(n, l), 0.0);
  let nv = max(dot(n, v), 0.02);
  let a = max(sq(s.rough), 0.006);
  let visible = 0.5 / max(mix(2.0 * nl * nv, nl + nv, a), 1e-3);
  let f = s.mirror + (1.0 - s.mirror) * schlick(dot(v, h));
  return f * ggx(max(dot(n, h), 0.0), a) * visible * nl;
}

/// The share of light from all around that a rough surface mirrors, after Karis.
fn mirrored(mirror: vec3f, rough: f32, nv: f32) -> vec3f {
  let r = rough * vec4f(-1.0, -0.0275, -0.572, 0.022) + vec4f(1.0, 0.0425, 1.04, -0.04);
  let a = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
  let ab = vec2f(-1.04, 1.04) * a + r.zw;
  return mirror * ab.x + saturate(50.0 * mirror.g) * ab.y;
}

/// Radius of the thinnest wire that is drawn, in pixels. Thinner ones are drawn like this, and as much dimmer.
const THINNEST = 0.6;

/// From 0 for a wire so thin that its lit side may be less than a pixel wide, to 1 for one that shows its roundness.
fn roundness(pixels: f32) -> f32 { return smoothstep(3.0, 12.0, pixels); }

/// One normal stands for all sides of a thin wire. Otherwise each pixel along the wire finds another side, and they
/// twinkle. A rougher surface then makes up for the sides that do not face the light.
fn wireNormal(normal: vec3f, p: vec3f, pixels: f32) -> vec3f {
  return mix(normalize(-p) + 0.5 * scene.light, normal, roundness(pixels));
}
/// How directly the sun shines on a round bar, on average over the side that one sees. From behind, that is a thin crescent.
fn wireFacing(view: vec3f) -> f32 {
  let phase = acos(clamp(dot(view, scene.light), -1.0, 1.0));
  return ((PI - phase) * cos(phase) + sin(phase)) * 0.25;
}
fn wireRoughness(rough: f32, pixels: f32) -> f32 { return mix(0.7, rough, roundness(pixels)); }

/// How much of a pattern to show whose period is `size` metres, when a pixel covers `pixel` metres.
fn resolved(size: f32, pixel: f32) -> f32 { return saturate(1.6 - 3.2 * pixel / size); }

/// Coverage of a line `wide` metres wide at a signed distance, seen by pixels of a size.
fn line(distance: f32, wide: f32, pixel: f32) -> f32 {
  return saturate((wide * 0.5 - abs(distance)) / pixel + 0.5) * saturate(wide / pixel);
}
