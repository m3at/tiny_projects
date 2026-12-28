// Where the aircraft has been. Points run from the aircraft itself (0) back in time; those past
// the end of the trail repeat the oldest one.

struct TrailPoint {
  // Relative to the camera. Whatever floats in the air has drifted by frame.wind * age since.
  position: vec3f,
  // Seconds since the aircraft was here.
  age: f32,
  // Unit vector along the right wing.
  right: vec3f,
  // Load factor in g.
  load: f32,
  // Metres per second.
  speed: f32,
  // How far the afterburner was lit, in [0, 1].
  afterburner: f32,
  // Metres flown up to here.
  travelled: f32,
  // 1 if the jet flew here, 0 if something with propellers did.
  jet: f32,
  // Where the right wingtip was: metres to the right and up.
  tip: vec2f,
  // How deep the hull was in the water, and how fast the tanks were being emptied, both from 0 to 1.
  immersion: f32,
  pour: f32,
  // Metres per second at which it met the water, fading.
  impact: f32,
  // Whether probes scooped up water.
  scoop: f32,
  // How much water was still running off the hull.
  drip: f32,
}

var<storage, read> trail: array<TrailPoint, TRAIL_POINTS>;

/// The aircraft on its way from one point to the next.
fn trailBetween(index: u32, part: f32) -> TrailPoint {
  let a = trail[index];
  let b = trail[index + 1u];
  return TrailPoint(
    mix(a.position, b.position, part),
    mix(a.age, b.age, part),
    normalize(mix(a.right, b.right, part)),
    mix(a.load, b.load, part),
    mix(a.speed, b.speed, part),
    mix(a.afterburner, b.afterburner, part),
    mix(a.travelled, b.travelled, part),
    mix(a.jet, b.jet, part),
    mix(a.tip, b.tip, part),
    mix(a.immersion, b.immersion, part),
    mix(a.pour, b.pour, part),
    mix(a.impact, b.impact, part),
    mix(a.scoop, b.scoop, part),
    mix(a.drip, b.drip, part));
}
