// The plane on which all maps lie: azimuthal equidistant around the anchor, in kilometres, x east and y north.

/// Radius of the Earth, which air.wgsl calls EARTH_KM: some shaders have only one of the two files.
const SPHERE_KM = EARTH_RADIUS * 1e-3;

fn sphereFromPlane(q: vec2f) -> vec3f {
  let r = length(q);
  let a = r / SPHERE_KM;
  let across = q / max(r, 1e-6);
  return vec3f(across.x * sin(a), cos(a), -across.y * sin(a));
}

/// Cells that clearance.wgsl searches either way.
const CLEAR_SEARCH = 48;

/// The distance in cells that is certainly clear around any point within a cell, given what clearance.wgsl found and the
/// diagonal of a cell. Beyond the search there may be anything.
fn clearCells(squared: f32, diagonal: f32) -> f32 { return max(min(sqrt(squared), f32(CLEAR_SEARCH)) - diagonal, 0.0); }

/// For a point relative to the anchor, in kilometres.
fn planeAt(p: vec3f) -> vec2f {
  let across = length(p.xz);
  let r = SPHERE_KM * atan2(across, p.y + SPHERE_KM);
  return vec2f(p.x, -p.z) * select(r / across, 1.0, across < 1e-5);
}
