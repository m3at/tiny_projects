// What clouds hide of the surface behind them, going by the previous frame, so that it need not be
// shaded. Found per block of pixels in a pass of its own: textures read in the surface shader itself
// would make it take longer to compile.

// Pixels per side of a block, as in cloud-bounds.ts.
const COVER_BLOCK = 8u;

fn coverBlocks() -> vec2u { return (vec2u(frame.size) + COVER_BLOCK - 1u) / COVER_BLOCK; }

@group(0) @binding(46) var<storage, read_write> coverOut: array<f32>;
@group(0) @binding(61) var resolvedClouds: texture_2d<f32>;
@group(0) @binding(62) var resolvedDistance: texture_2d<f32>;

/// Distance beyond which opaque clouds cover this block and some pixels around it, or 0.
fn coverAt(block: vec2u) -> f32 {
  let uv = (vec2f(block) + 0.5) * f32(COVER_BLOCK) / frame.size;
  // It may have had another resolution.
  let size = vec2f(textureDimensions(resolvedDistance));
  let limit = vec2i(size) - 1;
  let cloudAt = textureLoad(resolvedDistance, min(vec2i(uv * size), limit), 0).r;
  if (frame.reset == 1.0 || cloudAt >= CLOUD_RANGE) { return 0.0; }
  let previous = previousUv(viewRay(uv) * cloudAt, vec3f(frame.cloudMotion.x, 0.0, frame.cloudMotion.y));
  // Gaps of a few pixels and what they uncover next are still drawn.
  const MARGIN = 4.0;
  let reach = (f32(COVER_BLOCK) * 0.5 + MARGIN) / frame.size;
  if (previous.z <= 0.0 || any(abs(previous.xy - 0.5) > 0.5 - reach)) { return 0.0; }
  // After a jump of the camera another cloud, or none, was there.
  let before = textureLoad(resolvedDistance, vec2i(previous.xy * size), 0).r;
  if (abs(before - cloudAt) > 0.1 * cloudAt) { return 0.0; }
  var through = vec4f(0.0);
  var farthest = 0.0;
  for (var y = -1.0; y < 1.1; y += 0.4) {
    for (var x = -1.0; x < 1.1; x += 0.4) {
      let at = previous.xy + vec2f(x, y) * reach;
      through += textureGather(3, resolvedClouds, linearClamp, at);
      farthest = max(farthest, textureLoad(resolvedDistance, clamp(vec2i(at * size), vec2i(0), limit), 0).r);
    }
  }
  return select(0.0, farthest, dot(through, vec4f(1.0)) < 0.002);
}

@compute @workgroup_size(8, 4)
fn coverSurface(@builtin(global_invocation_id) id: vec3u) {
  let blocks = coverBlocks();
  if (all(id.xy < blocks)) { coverOut[id.y * blocks.x + id.x] = coverAt(id.xy); }
}
