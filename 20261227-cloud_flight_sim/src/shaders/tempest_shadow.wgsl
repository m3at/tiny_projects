// What the great storm adds to the optical depths of the other clouds, so that everything that receives
// their shadows, also the sea, the land and the haze, receives those of the storm.

/// Optical depths (see lightField) of the storm for a point in cloud space.
fn depthsAbove(c: vec3f) -> vec3f {
  // So large that the shadow would be there at once if they grew at an even pace.
  let presence = exp2(10.0 * (tempestPresence() - 1.0));
  let centre = frame.cirrusCamera * 1000.0 + frame.tempest.xy;
  let v = vec3f(c.x - centre.x, c.y + CLOUD_FLOOR, c.z - centre.y);
  let outside = dot(v.xz, v.xz) - sq(TEMPEST_REACH);
  if (outside < 0.0) { return presence * tempestDepths(v).rgb; }
  // Where the light passes into the volume.
  let a = max(dot(frame.light.xz, frame.light.xz), 1e-6);
  let b = dot(v.xz, frame.light.xz);
  let disc = b * b - a * outside;
  if (disc <= 0.0 || b > 0.0) { return vec3f(0.0); }
  let entry = v + frame.light * ((-b - sqrt(disc)) / a);
  if (entry.y > TEMPEST_TOP) { return vec3f(0.0); }
  return vec3f(presence * tempestDepths(entry).r, 0.0, 0.0);
}
