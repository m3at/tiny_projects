// Where rays cannot meet clouds. A cone per block of rays finds the slices of distance that are
// certainly empty for all of them, one per bit, and the march skips those.

// Rays per side of a block, as in cloud-bounds.ts.
const BLOCK = 8u;
const SLICES = 128u;
// Slices grow with distance, from this length (m) divided by 17 to 1/25 of it.
const SLICE_START = 500.0;
const SLICE_DENSITY = f32(SLICES) / log2(1.0 + CLOUD_RANGE / SLICE_START);

struct Bounds {
  empty: vec4u,
  wake: WakeReach,
}

@group(0) @binding(45) var<storage, read_write> boundsOut: array<Bounds>;

fn sliceOf(t: f32) -> u32 { return min(u32(log2(1.0 + t / SLICE_START) * SLICE_DENSITY), SLICES - 1u); }
fn sliceStart(slice: u32) -> f32 { return (exp2(f32(slice) / SLICE_DENSITY) - 1.0) * SLICE_START; }

/// Bits for all slices from the given one on.
fn slicesFrom(slice: u32) -> vec4u {
  let skipped = clamp(vec4i(i32(slice)) - vec4i(0, 32, 64, 96), vec4i(0), vec4i(32));
  return select(vec4u(0xffffffffu) << vec4u(skipped), vec4u(0u), skipped == vec4i(32));
}

fn firstSlice(bits: vec4u) -> u32 {
  let at = select(firstTrailingBit(bits) + vec4u(0u, 32u, 64u, 96u), vec4u(SLICES), bits == vec4u(0u));
  return min(min(at.x, at.y), min(at.z, at.w));
}

/// The first stretch from `t` on that is not known to be empty.
fn nextStretch(empty: vec4u, t: f32) -> vec2f {
  let slice = sliceOf(t);
  let first = firstSlice(~empty & slicesFrom(slice));
  if (first == SLICES) { return vec2f(1e9); }
  let last = firstSlice(empty & slicesFrom(first));
  return vec2f(select(sliceStart(first), t, first == slice), select(sliceStart(last), 1e9, last == SLICES));
}

/// Radius around `c` that is certainly free of cloud, or a negative depth below the surface.
fn clearance(c: vec3f, level: u32) -> f32 {
  let field = sampleClip(c, level);
  let gap = max(field.r - DETAIL_REACH, -field.a - BASE_REACH);
  if (gap > 300.0) { return gap; }
  let relief = cumulusRelief(sampleShape(c), field.b);
  return max(gap, billowGap(field.r + field.b * (ENVELOPE_REACH - relief) - DETAIL_REACH, field.b));
}

@compute @workgroup_size(8, 4)
fn boundClouds(@builtin(global_invocation_id) id: vec3u) {
  let blocks = (vec2u(frame.cloudSize) + BLOCK - 1u) / BLOCK;
  if (any(id.xy >= blocks)) { return; }
  let dir = viewRay((vec2f(id.xy) + 0.5) * f32(BLOCK) / frame.cloudSize);
  // From the centre of a block to the rays in its corners, wherever jitter takes them.
  let spread = f32(BLOCK) * 0.5 * sqrt(2.0) * frame.pixelAngle * frame.size.y / frame.cloudSize.y;
  let above = cloudLayer(normalize(dir + vec3f(0.0, spread, 0.0)));
  let below = cloudLayer(normalize(dir - vec3f(0.0, spread, 0.0)));
  let end = max(above.y, below.y);
  var t = min(above.x, below.x);
  var empty = vec4u(0xffffffffu);
  for (var i = 0; i < 80 && t < end; i++) {
    let p = dir * t;
    let c = toCloudSpace(p);
    let radius = t * spread;
    var free = max(-c.y, c.y - CLOUD_HEIGHT);
    if (free <= 0.0) {
      // The march blends levels by picking one or the other at random.
      let level = clipLevel(p, 0.0);
      let next = clipLevel(p, 1.0);
      free = clearance(c, level);
      if (next != level) { free = min(free, clearance(c, next)); }
    }
    if (free > radius * 1.05) {
      t += sqrt(free * free - radius * radius);
      continue;
    }
    // Nothing gets through this much cloud.
    if (free < -100.0 - radius) { break; }
    let slice = sliceOf(t);
    empty[slice / 32u] &= ~(1u << (slice % 32u));
    t = sliceStart(slice + 1u) * 1.0001;
  }
  boundsOut[id.y * blocks.x + id.x] = Bounds(empty & ~slicesFrom(sliceOf(t)), wakeAlong(dir, spread));
}
