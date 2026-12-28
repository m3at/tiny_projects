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
  // 1 if the jet flew here, 0 if the propeller aircraft did.
  jet: f32,
}

@group(0) @binding(60) var<storage, read> trail: array<TrailPoint, TRAIL_POINTS>;
