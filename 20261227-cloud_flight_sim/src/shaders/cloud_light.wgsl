// Optical depth from every coarse voxel towards the sun, the zenith and the ground. Some of its
// bricks are refreshed each frame; the sun and the clouds move slowly enough not to notice.

var volumeOut: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn lightMain(@builtin(global_invocation_id) id: vec3u) {
  let brick = bricks[id.x / 8u];
  if (id.z >= u32(LIGHT_SIZE * 0.5) >> brick.level) { return; }
  let voxel = VOXEL * 2.0 * f32(1u << brick.level);
  let column = brick.coord * 8 + vec2i(i32(id.x % 8u), i32(id.y));
  let p = (vec3f(f32(column.x), f32(id.z), f32(column.y)) + 0.5) * voxel;
  let directions = array(frame.light, vec3f(0.0, 1.0, 0.0), vec3f(0.0, -1.0, 0.0));
  var tau = vec3f(0.0);
  for (var axis = 0; axis < 3; axis++) {
    var t = 0.0;
    var stride = voxel * 0.75;
    for (var i = 0; i < 18; i++) {
      let q = p + directions[axis] * (t + stride * 0.5);
      if (q.y > CLOUD_HEIGHT || q.y < 0.0) { break; }
      let coarse = u32(clamp(log2(stride / VOXEL), f32(brick.level), f32(CLIP_LEVELS - 1u)));
      tau[axis] += textureSampleLevel(clipField, linearRepeat, clipAt(q, coarse), 0.0).g * stride;
      t += stride;
      stride *= 1.22;
    }
  }
  tau = min(tau * EXTINCTION + depthsAbove(p), vec3f(400.0));
  let slice = u32(LIGHT_SIZE - LIGHT_SIZE / f32(1u << brick.level)) + id.z;
  let texel = vec2u(column & vec2i(127));
  textureStore(volumeOut, vec3u(texel, slice), vec4f(tau, 1.0));
}
