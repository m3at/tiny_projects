// The shape of the active volcanoes, shared by the terrain and its shading. `at` is relative to the
// crater. Mirrored in render/islands.ts.

const CRATER_RADIUS = 270.0;
const LAVA_LAKE_RADIUS = 150.0;
const CRATER_DEPTH = 150.0;
const LAVA_FLOWS = 3;

/// Radiance of molten lava at its brightest: an orange glow by day. Less at night, as eyes that are used
/// to the dark would see nothing but glare.
fn moltenLight() -> vec3f { return vec3f(2.6, 0.52, 0.045) * mix(1.0, 0.2, frame.night); }

fn craterRim(radius: f32) -> f32 { return radius * 0.42; }

/// Where lava flows end, from the crater. Only the first reaches the sea.
fn lavaReach(i: i32, radius: f32) -> f32 { return radius * (1.0 - 0.27 * f32((i * 2) % 3)); }

/// Compass direction of a lava flow at a distance from the crater.
fn lavaFlow(i: i32, r: f32, first: f32) -> f32 {
  let phase = first * 3.0 + f32(i) * 2.0;
  let aside = 70.0 * sin(r / 350.0 + phase) + 26.0 * sin(r / 131.0 + phase * 2.0);
  // Two are side by side.
  return first + array(0.0, 0.65, -1.7)[i] + aside * smoothstep(300.0, 900.0, r) / max(r, 1.0);
}

/// Height of the cone `r` metres from its axis. It steepens towards the top, which ends at the crater.
fn coneHeight(r: f32, radius: f32) -> f32 {
  let x = 1.0 - r / radius;
  let k = 1.0 - CRATER_RADIUS / radius;
  return craterRim(radius) * (0.8 * x * abs(x) + 0.2 * x) / (0.8 * k * k + 0.2 * k);
}

/// Half the width of the beds in which the lava runs. They fan out as it gets slower.
fn lavaWidth(r: f32, radius: f32) -> f32 { return mix(20.0, 105.0, pow(min(r / radius, 1.1), 1.5)); }

/// Distance in metres from the middle of the nearest bed, and from the molten rock in it, which runs in
/// strands that part and meet, and is crusted over in places. Then metres across and the number of the bed.
fn lavaDistance(at: vec2f, first: f32, radius: f32) -> vec4f {
  let r = length(at);
  let bearing = atan2(at.x, -at.y);
  let width = lavaWidth(r, radius);
  var nearest = vec4f(1e4);
  for (var i = 0; i < LAVA_FLOWS; i++) {
    let turn = (bearing - lavaFlow(i, r, first)) / (2.0 * PI);
    let side = (turn - round(turn)) * 2.0 * PI * r;
    if (abs(side) > nearest.x) { continue; }
    var molten = 1e4;
    // They thin out and freeze towards their end.
    let end = lavaReach(i, radius);
    let running = select(falloff(0.7 * end, end, r), 1.0, i == 0);
    for (var j = 0; j < 3; j++) {
      let k = f32(j);
      let phase = first * 5.0 + f32(i) * 2.1 + k * 2.4;
      let middle = width * 0.68 * sin(r / (150.0 + 60.0 * k) + phase);
      let half = running * width * select(0.16, 0.24, j == 0) * (0.75 + 0.35 * sin(r / 83.0 + phase * 3.0)) -
        width * select(0.12, 0.0, j == 0) * (1.0 + sin(r / 290.0 + phase * 1.7));
      molten = min(molten, abs(side - middle) - half);
    }
    molten += max(r - end, 0.0) * f32(i > 0);
    nearest = vec4f(abs(side), molten, side, f32(i));
  }
  return nearest;
}

// Steam where the lava runs into the sea, fumes above its flows, and a fountain in the lake.
const PLUMES = LAVA_FLOWS + 2;

struct Plume {
  // The way from its foot to its top.
  foot: vec3f,
  axis: vec3f,
  // At the foot and at the top.
  width: vec2f,
}

fn plume(i: i32) -> Plume {
  let radius = frame.volcano.z;
  let drift = vec3f(frame.wind.x, 0.0, frame.wind.y);
  var at = frame.volcano.xy;
  var height = craterRim(radius) - CRATER_DEPTH;
  var axis = vec3f(0.0, 60.0 + 25.0 * sin(frame.time * 1.3) * sin(frame.time * 0.47), 0.0);
  var width = vec2f(7.0, 26.0);
  if (i <= LAVA_FLOWS) {
    let inland = i > 0;
    let r = radius * select(1.0, 0.27 + 0.09 * f32(i), inland);
    let bearing = lavaFlow(i % LAVA_FLOWS, r, frame.volcano.w);
    at += r * vec2f(sin(bearing), -cos(bearing));
    height = max(coneHeight(r, radius), 0.0);
    axis = select(vec3f(0.0, 420.0, 0.0), vec3f(0.0, 260.0, 0.0), inland) + 24.0 * drift;
    width = select(vec2f(40.0, 180.0), vec2f(25.0, 120.0), inland);
  }
  return Plume(vec3f(at.x, height - altitudeAt(vec3f(at.x, 0.0, at.y)), at.y), axis, width);
}

/// The point on the axis of a plume that a ray passes closest to.
fn nearestOnPlume(dir: vec3f, p: Plume) -> vec3f {
  let b = dot(dir, p.axis);
  let along = (b * dot(dir, p.foot) - dot(p.axis, p.foot)) / max(dot(p.axis, p.axis) - b * b, 1e-3);
  return p.foot + p.axis * clamp(along, 0.0, 1.0);
}

/// Whether a ray, or any within `spread` metres of it per metre, may pass through a plume.
fn plumeAhead(dir: vec3f, spread: f32) -> bool {
  if (frame.volcano.z == 0.0 || dot(frame.volcano.xy, frame.volcano.xy) > sq(30000.0)) { return false; }
  for (var i = 0; i < PLUMES; i++) {
    let p = plume(i);
    let near = nearestOnPlume(dir, p);
    let t = dot(near, dir);
    if (t > -p.width.y && length(dir * t - near) < p.width.y + spread * max(t, 0.0)) { return true; }
  }
  return false;
}

// The ash above it (ash.wgsl). In metres, as the bounds in render/ash.ts expect: from the lava lake up
// to the level at which it floats away, and how far it gets.
const ASH_RISE = 3300.0;
const ASH_LENGTH = 18000.0;
// Extinction above the crater (1/m).
const ASH_EXTINCTION = 0.035;

fn lakeAltitude() -> f32 { return craterRim(frame.volcano.z) - CRATER_DEPTH; }

fn downwind() -> vec2f { return normalize(frame.wind + vec2f(1e-4, 0.0)); }

/// Metres that ash has moved. The wind carries it on; twice as fast looks right near the crater, too. Jumps
/// by multiples of the periods of whatever is moved.
fn ashDrift() -> f32 { return 2.0 * (frame.worldCamera.x - frame.cloudCamera.x); }

/// Of waves that move with the ash, `a` metres along the plume, to be divided by their length.
fn ashWave(a: f32) -> f32 { return 2.0 * PI * (a - ashDrift()); }

/// Half the height and width of the plume, which comes in puffs.
fn ashSize(a: f32) -> vec2f {
  let puffs = 1.0 + 0.13 * sin(ashWave(a) / 1024.0) * falloff(1500.0, 5000.0, a);
  return puffs * (90.0 + vec2f(950.0 * (1.0 - exp(-a / 3800.0)), 0.21 * a));
}

/// How far aside its axis has been blown.
fn ashSway(a: f32) -> f32 {
  return -0.03 * a * (sin(ashWave(a) / 8192.0) + 0.3 * sin(ashWave(a) / 4096.0 + 1.0));
}

/// Extinction in the middle of the plume, which thins out as it spreads.
fn ashExtinction(a: f32) -> f32 {
  return ASH_EXTINCTION / (1.0 + sq(a / 3600.0)) * falloff(0.55 * ASH_LENGTH, ASH_LENGTH, a) * frame.ash;
}

/// Share of the light that the plume lets through to a camera-relative point on land or sea.
fn ashShadow(p: vec3f) -> f32 {
  if (frame.ash == 0.0) { return 1.0; }
  // Where the light crosses the level at which the ash floats.
  let light = frame.light / max(frame.light.y, 0.08);
  let o = p.xz + light.xz * (lakeAltitude() + ASH_RISE - 300.0 - altitudeAt(p)) - frame.volcano.xy;
  let wind = downwind();
  let s = dot(o, wind);
  let a = s + ASH_RISE;
  if (s < -900.0 || s > ASH_LENGTH) { return 1.0; }
  let size = ashSize(a);
  let aside = (dot(o, vec2f(-wind.y, wind.x)) - ashSway(a)) / size.y;
  let thick = 1.4 * size.x * max(1.0 - aside * aside, 0.0) * smoothstep(-900.0, 600.0, s) * falloff(0.5 * ASH_LENGTH, ASH_LENGTH, s);
  return exp(-ashExtinction(a) * thick * length(light));
}
