// The aircraft as seen by everything around it. Body space: metres from the centre of gravity, +x right wing,
// +y up, -z nose.

/// A thin trapezoid with chords along +z.
struct Caster {
  root: vec3f,
  rootChord: f32,
  span: vec3f,
  tipChord: f32,
}

/// An elliptical tube along z: where it opens, reaches its full size, begins to taper and ends.
struct Hull {
  centre: vec2f,
  size: vec2f,
  ends: vec4f,
}

struct Box {
  low: vec3f,
  high: vec3f,
}

struct Aircraft {
  // Rest pose in body space to camera-relative world space; 0 is the airframe itself.
  parts: array<mat4x4f, 14>,
  casters: array<Caster, 8>,
  hulls: array<Hull, 6>,
  // Centre and radius of each propeller.
  propellers: array<vec4f, 2>,
  // Bounds of the flames at present, the vapour above the wings and the vapour cone.
  volumes: array<Box, 3>,
  // Centre and radius of the starboard nozzle's exit.
  nozzle: vec4f,
  output: vec2f,
  spin: f32,
  afterburner: f32,
  vapour: f32,
  // Strength of the vapour cone around the speed of sound.
  cone: f32,
  // One of the constants MODEL_*.
  model: u32,
  casterCount: u32,
  hullCount: u32,
  // Mean density of the cloud at the aircraft.
  cloud: f32,
  // From 0 when dry to 1 after a while in cloud.
  wet: f32,
  // Height of the water below it, relative to the camera, and whether there is an image of it for that to
  // mirror, from 0 to 1.
  water: f32,
  mirrored: f32,
  // How wet the hull still is from the sea, from 0 to 1.
  soaked: f32,
  // Heights of the keel at the step and of the water at rest, half the width between the chines, and where
  // the step is, all 0 without a hull.
  hull: vec4f,
  // Where the hull starts and ends.
  hullEnds: vec2f,
  // Blades of each propeller.
  blades: f32,
}

var<uniform> aircraft: Aircraft;
/// Turns directions from world to body space.
fn worldToBody() -> mat3x3f {
  let airframe = aircraft.parts[0];
  return transpose(mat3x3f(airframe[0].xyz, airframe[1].xyz, airframe[2].xyz));
}

/// Light left after the wings, tail, fins and hulls between a point and its source, with an edge that is `blur`
/// metres wide close by. All in body space.
fn airframeShadow(p: vec3f, sun: vec3f, blur: f32) -> f32 {
  var light = 1.0;
  for (var i = 0u; i < aircraft.casterCount; i++) {
    let c = aircraft.casters[i];
    // Chords run along z, so where the ray crosses the plane is a problem in xy alone.
    let q = c.root - p;
    let d = sun.x * c.span.y - sun.y * c.span.x;
    if (abs(d) < 1e-4) { continue; }
    let t = (q.x * c.span.y - q.y * c.span.x) / d;
    let u = (q.x * sun.y - q.y * sun.x) / d;
    let chord = mix(c.rootChord, c.tipChord, u);
    let z = p.z + t * sun.z - c.root.z - u * c.span.z;
    let soft = blur + 0.02 * clamp(t, 0.0, 40.0);
    let inside = min(min(z, chord - z), min(u, 1.0 - u) * length(c.span.xy));
    // Rays that start on the caster itself have to pass.
    light *= 1.0 - smoothstep(-soft, soft, inside) * smoothstep(0.1, 0.2, t);
  }
  for (var i = 0u; i < aircraft.hullCount; i++) {
    let hull = aircraft.hulls[i];
    // Where the ray comes closest to the axis, in a space where the tube is round.
    let q = (p.xy - hull.centre) / hull.size;
    let d = sun.xy / hull.size;
    let t = -dot(q, d) / max(dot(d, d), 1e-4);
    let z = p.z + t * sun.z;
    let e = hull.ends;
    let radius = sqrt(saturate((z - e.x) / (e.y - e.x))) * saturate((e.w - z) / (e.w - e.z));
    let miss = length(q + d * t);
    let soft = 0.04 + blur + 0.04 * clamp(t, 0.0, 40.0);
    light *= 1.0 - (1.0 - smoothstep(radius - soft, radius + soft, miss)) * step(0.01, radius) * smoothstep(0.1, 0.4, t);
  }
  return light;
}

/// Light from a direction that the aircraft leaves at a camera-relative point around it.
fn aircraftShade(p: vec3f, dir: vec3f, blur: f32) -> f32 {
  let away = p - aircraft.parts[0][3].xyz;
  let behind = -dot(away, dir);
  let reach = max(aircraft.hullEnds.y + 4.0, 9.0) + 0.02 * behind;
  if (behind < -reach || dot(away, away) - sq(behind) > sq(reach)) { return 1.0; }
  let toBody = worldToBody();
  return airframeShadow(toBody * away, toBody * dir, blur);
}
