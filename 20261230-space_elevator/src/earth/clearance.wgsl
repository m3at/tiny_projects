// How far the air is clear around a place, so that a ray can cross it in one step: distances to the nearest cell with a
// cloud in it, first along rows, then across them, and for volumes along the columns too. A cell counts as a cube
// around its middle, and all that is not known for sure is taken off, so that no cloud is ever skipped.

const NOTHING = 1e4;

/// Squared distances in cells.
var clearFrom: texture_3d<f32>;
var clearOut: texture_storage_3d<r32float, write>;

fn nearestAlong(id: vec3u, axis: vec3i) -> f32 {
  let size = vec3i(textureDimensions(clearFrom));
  var least = NOTHING;
  for (var i = -CLEAR_SEARCH; i <= CLEAR_SEARCH; i++) {
    let at = vec3i(id) + axis * i;
    if (any(at < vec3i(0)) || any(at >= size)) { continue; }
    least = min(least, textureLoad(clearFrom, at, 0).r + f32(i * i));
  }
  return least;
}

@compute @workgroup_size(8, 8)
fn clearRows(@builtin(global_invocation_id) id: vec3u) { textureStore(clearOut, id, vec4f(nearestAlong(id, vec3i(1, 0, 0)))); }

@compute @workgroup_size(8, 8)
fn clearAcross(@builtin(global_invocation_id) id: vec3u) { textureStore(clearOut, id, vec4f(nearestAlong(id, vec3i(0, 1, 0)))); }

@compute @workgroup_size(8, 8)
fn clearColumns(@builtin(global_invocation_id) id: vec3u) { textureStore(clearOut, id, vec4f(nearestAlong(id, vec3i(0, 0, 1)))); }
