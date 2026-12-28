struct Ambient {
  // Mean radiance of the upper hemisphere.
  sky: vec3f,
  // Mean radiance arriving from below.
  ground: vec3f,
}

/// The light from above at a camera-relative point on the sea or land, which is not the same everywhere
/// below the great storm. Some of it comes in from the side.
fn skyOver(p: vec3f) -> vec3f {
  if (tempestPresence() == 0.0) { return ambient.sky; }
  let gloom = tempestGloom(p);
  let sky = ambient.sky / belowTempest(tempestGloom(vec3f(0.0)));
  return mix(sky, vec3f(luminance(sky)), 0.8 * gloom) * mix(vec3f(1.0), vec3f(0.32, 0.46, 0.42), gloom);
}

/// What water at `p` mirrors from direction `dir`, where the great storm may hide the `sky`.
fn mirroredBelowTempest(sky: vec3f, p: vec3f, dir: vec3f) -> vec3f {
  let hidden = tempestAbove(p, dir);
  if (hidden <= 0.0) { return sky; }
  let grey = luminance(ambient.sky / belowTempest(tempestGloom(vec3f(0.0))));
  return mix(sky, 0.5 * grey * underTempest(1.0), hidden);
}
