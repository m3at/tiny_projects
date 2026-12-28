// Plants trees on the islands around the camera, and sets what the CPU placed on the ground.

@group(0) @binding(100) var<storage, read_write> instances: array<Instance>;
@group(0) @binding(101) var<storage, read_write> draws: array<Draw>;
// Corners of eight by eight cells, and the ring that they belong to; or SETTLE and which sixty-four props.
@group(0) @binding(107) var<storage, read> tiles: array<vec4i>;
@group(0) @binding(102) var<uniform> clearings: array<vec4f, CLEARINGS>;

@group(0) @binding(105) var<storage, read_write> props: array<Instance>;

struct Draw {
  indexCount: u32,
  instanceCount: atomic<u32>,
  firstIndex: u32,
  baseVertex: i32,
  firstInstance: u32,
}

const THICKET = 6;
const RING_REACH = 0.5 * TREE_CELL * f32(RING_CELLS - 8);

/// Which of its four children stands for a cell of the given ring.
fn favourite(cell: vec2i, ring: u32) -> vec2i {
  let count = WRAP_CELLS >> ring;
  return vec2i(hash22(((cell % count) + count) % count, 300 + i32(ring)).xy + 0.5);
}

/// Sunlight left by hills between a point and the sun.
fn hillShade(p: vec3f) -> f32 {
  var visible = 1.0;
  var t = 25.0;
  for (var i = 0; i < 10; i++) {
    let q = p + frame.light * t;
    let clearance = altitudeAt(q) - landHeight(q);
    visible = min(visible, 0.5 + 10.0 * clearance / t);
    t *= 1.7;
  }
  return smoothstep(0.0, 1.0, visible);
}

/// Whether the ground rises well above the line of sight to a point. Half of a jungle is behind the rim of
/// the rock that it grows on.
fn behindGround(p: vec3f) -> bool {
  let range = length(p);
  for (var t = 5.0; t < min(range, 1200.0); t *= 1.6) {
    let q = p * (1.0 - t / range);
    if (landAt(q, 0.0) > altitudeAt(q) + 3.0) { return true; }
  }
  return false;
}

/// Turn about the vertical, then a lean towards a horizontal direction.
fn standing(yaw: f32, lean: vec2f) -> vec4f {
  let a = vec4f(0.0, sin(yaw * 0.5), 0.0, cos(yaw * 0.5));
  let b = normalize(vec4f(lean.y * 0.5, 0.0, -lean.x * 0.5, 1.0));
  return vec4f(b.w * a.xyz + a.w * b.xyz + cross(b.xyz, a.xyz), b.w * a.w - dot(b.xyz, a.xyz));
}

/// Sets things that the CPU has placed on the ground. Until then, `shade` says whether they belong
/// there, and their height is above the ground or the sea.
fn settle(i: u32) {
  if (i >= arrayLength(&props) || props[i].scale == 0.0) { return; }
  var p = props[i].position;
  let samples = floor(props[i].shade / 2.0);
  if (props[i].shade % 2.0 > 0.0) { p.y += max(landHeight(p), 0.0); }
  p.y -= frame.altitude + dot(p.xz, p.xz) / (2.0 * EARTH_RADIUS);
  let middle = p + vec3f(0.0, 6.0 * min(props[i].scale, 2.0), 0.0);
  props[i].position = p;
  props[i].shade = cloudShadow(middle) * hillShade(middle) + 2.0 * samples;
}

/// The samples that belong to the coarser of two versions, as in population.ts.
fn coarser(range: f32, limit: f32) -> u32 {
  return (1u << u32(4.0 * saturate((range / limit - FADE) / (1.0 - FADE)) + 0.5)) - 1u;
}

fn pack(color: vec3f, random: f32) -> u32 { return pack4x8unorm(vec4f(sqrt(color), random)); }

/// Whether anything within `radius` of a point can be in view.
fn inView(p: vec3f, radius: f32) -> bool {
  let depth = dot(p, frame.forward) + radius;
  return depth > 0.0 && abs(dot(p, frame.right)) < depth * dot(frame.right, frame.right) + radius
    && abs(dot(p, frame.up)) < depth * dot(frame.up, frame.up) + radius;
}

/// Relative to the camera, with the height of the ground given above the sea.
fn onGround(p: vec2f, height: f32) -> vec3f {
  return vec3f(p.x, height - frame.altitude - dot(p, p) / (2.0 * EARTH_RADIUS), p.y);
}

/// One kernel for both, since every pipeline takes time to compile.
@compute @workgroup_size(8, 8)
fn populate(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u) {
  let tile = tiles[group.x];
  if (tile.z == SETTLE) { settle(u32(tile.x) * 64u + local.y * 8u + local.x); } else { plant(tile, local); }
}

fn plant(tile: vec4i, local: vec3u) {
  let ring = u32(tile.z);
  var cell = tile.xy + vec2i(local.xy);
  // How far away it can be seen depends on how many rings up it still is the favourite.
  var rank = ring;
  var parent = cell;
  while (rank < TREE_RINGS - 1u && all((parent & vec2i(1)) == favourite(parent >> vec2u(1u), rank + 1u))) {
    parent = parent >> vec2u(1u);
    rank++;
  }
  for (var r = ring; r > 0u; r--) { cell = cell * 2 + favourite(cell, r); }
  let p = (vec2f(cell) + 0.5) * TREE_CELL - frame.worldCamera;
  let range = length(p);
  let reach = RING_REACH * f32(1u << ring);
  if (range >= reach || (ring > 0u && range < 0.5 * reach)) { return; }
  // A thicket of smaller ones on limestone.
  let level = terrainLevel(p);
  let cover = textureSampleLevel(terrainCover, linearRepeat, terrainAt(p, level), level, 0.0);
  let count = select(1, THICKET, cover.r * cover.g > 0.5);
  for (var i = 0; i < count; i++) { grow(cell, i, rank); }
}

fn draw(model: u32, tree: Instance) {
  let count = &draws[model].instanceCount;
  let slot = atomicAdd(count, 1u);
  if (slot >= CAPACITY[model]) {
    atomicSub(count, 1u);
    return;
  }
  instances[FIRST_INSTANCE[model] + slot] = tree;
}

/// The tree with the given number in a cell.
fn grow(cell: vec2i, number: i32, rank: u32) {
  let wrapped = ((cell % WRAP_CELLS) + WRAP_CELLS) % WRAP_CELLS;
  let h = hash22(wrapped, 310 + 2 * number);
  let p = (vec2f(cell) + 0.5 + 0.9 * (h.xy - 0.5)) * TREE_CELL - frame.worldCamera;
  let range = length(p);
  let seen = RING_REACH * f32(1u << rank) * (0.75 + 0.25 * h.w);
  var size = falloff(0.75, 1.0, range / seen);
  if (size <= 0.0) { return; }

  let level = terrainLevel(p);
  let field = sampleTerrain(p, level);
  let height = field.r;
  if (height < 1.8) { return; }
  let at = onGround(p, height);
  // With room for its shadow.
  if (!inView(at, 45.0)) { return; }
  // The heightfield knows nothing of the arches cut out of it.
  let arch = archAhead(at, vec3f(0.0));
  if (arch >= 0 && hollow(at, arch).x > -4.0) { return; }

  let slope = field.ba;
  // What grows here. Trees start sooner than in land.wgsl to keep clear of the rock, except on limestone.
  let steep = 1.0 - 1.0 / sqrt(1.0 + dot(slope, slope));
  var cover = textureSampleLevel(terrainCover, linearRepeat, terrainAt(p, level), level, 0.0);
  // Towers of limestone are steeper, and overgrown wherever anything can hold on.
  let limestone = f32(cover.r * cover.g > 0.5);
  cover = vec4f(cover.rg * (1.0 - limestone), cover.ba);
  let world = vec3f(p.x + frame.worldCamera.x, height, p.y + frame.worldCamera.y);
  let broad = textureSampleLevel(shapeTile, linearRepeat, world / 2048.0, 0.0);
  let mottle = textureSampleLevel(detailTile, linearRepeat, world / 256.0, 2.0);
  let groves = textureSampleLevel(shapeTile, linearRepeat, vec3f(world.xz / 512.0, 0.4), 0.0);
  let wide = sampleTerrain(p, min(level + 5u, TERRAIN_LEVELS - 1u)).r;
  let ash = max(2.0 * cover.b - 1.0, 0.0);
  let ground = 1.0 - smoothstep(0.24, 0.34, rockiness(steep, mottle, cover, ash) - 0.28 * limestone * smoothstep(5.0, 18.0, height));
  let wooded = smoothstep(0.38, 0.5, woodiness(steep, broad, mottle, cover, ash, wide, limestone))
    * smoothstep(0.02, 0.09, cover.a);
  let inland = smoothstep(2.3, 3.4, height + (mottle.a - 0.5) * 1.2 + (broad.a - 0.5) * 1.6);

  // Palms line the beaches, singly at the edge of the sand and in groves behind it. Meadows have a tree
  // here and there.
  let fringe = smoothstep(1.8, 3.2, height) * smoothstep(0.42, 0.6, groves.a);
  var density = mix(0.75 * fringe, mix(0.07, 1.0, wooded), inland) * (1.0 - ash) * step(cover.g, 0.1);
  // Low jungle covers the tops and shoulders of limestone without a gap.
  let jungle = limestone * smoothstep(5.0, 12.0, height);
  density = mix(density, 1.2, jungle) * ground;
  for (var i = 0; i < CLEARINGS; i++) {
    let clearing = clearings[i];
    density *= mix(clearing.w, 1.0, smoothstep(0.6, 1.1, distance(p, clearing.xy) / max(clearing.z, 1.0)));
  }
  let keen = hash22(wrapped, 311 + 2 * number);
  size *= smoothstep(0.0, 0.12, density - keen.x);
  if (size <= 0.0) { return; }

  let palm = keen.y < mix(mix(1.0, 0.12, smoothstep(9.0, 26.0, height + 14.0 * (groves.g - 0.5))), 0.06, jungle);
  // Those that are seen from furthest away stand out of the jungle.
  size *= mix(mix(0.7, 1.25, keen.z), mix(0.35, 0.8, keen.z * keen.z) + 0.12 * f32(rank), jungle);
  // Some lean out over the edge.
  let bold = jungle * smoothstep(0.12, 0.3, steep) * step(0.8, keen.w);
  // The terrain in land.wgsl is the top of the canopy, and only the tallest crowns rise above it.
  let sunk = inland * mix(wooded, 1.2 - 0.8 * bold, jungle) * select(6.5, 5.0, palm) * size;
  if (bold == 0.0 && behindGround(at + vec3f(0.0, 13.0 * size - sunk, 0.0))) { return; }
  var tint = leafColor(broad.b * 1.6 - 0.95 + h.z * 0.9);
  tint *= 0.4 + 0.5 * mottle.r + 0.7 * h.x;
  if (palm) { tint = mix(vec3f(0.026, 0.05, 0.011), vec3f(0.055, 0.078, 0.018), h.z); }
  // Trunks bend towards the light over the water.
  let lean = select(-0.7 * bold * slope / max(length(slope), 0.1), -slope * 1.2 + (h.zw - 0.5) * 0.3, palm);
  let crown = at + vec3f(0.0, 9.0 * size - sunk, 0.0);
  // The finest version is for trees that stand alone. Of those in a wood there is only the crown to see.
  let apart = range / max(size, 0.3);
  let near = max(apart * select(1.0 + 1.2 * inland * wooded * (1.0 + 0.5 * frame.night), 1.3, palm), DETAIL[0] * jungle);
  let light = cloudShadow(crown) * hillShade(crown);
  let turn = standing(h.w * 6.28318 * 7.0, lean);
  // Each version gives way to the next one sample of a pixel at a time.
  var samples = 15u;
  let coarsest = select(3u, 2u, palm);
  for (var detail = 0u; detail <= coarsest && samples > 0u; detail++) {
    let further = select(0u, coarser(near, DETAIL[min(detail, 2u)]), detail < coarsest);
    let own = samples & ~further;
    samples = further;
    if (own == 0u) { continue; }
    let tree = Instance(
      vec3f(at.x, at.y - sunk, at.z), size, turn, pack(tint, h.x), pack(tint, h.y), light + 2.0 * f32(own), h.z * 6.28318);
    if (inView(at, 16.0 * size)) { draw(detail + select(TREE_DRAWS, PALM_DRAWS, palm), tree); }
    // As far as shadowVertex in world.wgsl lets them be seen.
    if (apart < shadowSight() && light > 0.02) { draw(SHADOW_DRAWS + min(detail, 1u) + select(2u, 0u, palm), tree); }
  }
}
