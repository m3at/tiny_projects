// Bakes the tiling close-up detail of the land, one array layer each: the crowns of a forest and loose
// ground, seen from above, and a rock face, seen from the side. r = height, g = a random shade per crown,
// block or stone, ba = slope.

var groundOut: texture_storage_2d_array<rgba8unorm, write>;
var groundMip: texture_2d_array<f32>;

const TILE_SIZE = 1024.0;

/// Domes scattered over a grid of `cells` across the tile, as (height, shade). `share` of the cells have one.
fn domes(uv: vec2f, cells: i32, share: f32, seed: i32) -> vec2f {
  let p = uv * f32(cells);
  let i = vec2i(floor(p));
  var best = vec2f(0.0);
  for (var k = 0; k < 9; k++) {
    let cell = i + vec2i(k % 3 - 1, k / 3 - 1);
    let h = hash3(wrap(vec3i(cell, 0), cells), seed);
    let g = hash3(wrap(vec3i(cell, 0), cells), seed + 1);
    if (g.x > share) { continue; }
    let d = length(p - vec2f(cell) - 0.15 - 0.7 * h.xy) / mix(0.5, 0.85, h.z);
    let height = mix(0.55, 1.0, g.y) * sqrt(max(1.0 - d * d, 0.0));
    if (height > best.x) { best = vec2f(height, g.z); }
  }
  return best;
}

fn crowns(uv: vec2f) -> vec2f {
  let at = vec3f(uv, 0.5);
  let bent = uv + vec2f(perlin(at, 60, 71), perlin(at, 60, 72)) * 0.005;
  let tall = domes(bent, 24, 0.75, 61);
  let low = domes(bent, 41, 1.0, 63) * vec2f(0.75, 1.0);
  let crown = select(low, tall, tall.x > low.x);
  // Boughs, then leaves.
  let boughs = domes(bent, 110, 1.0, 65).x;
  let leaves = 0.5 + 0.8 * perlin(at, 256, 73) + 0.5 * perlin(at, 420, 74);
  return vec2f(crown.x * (0.75 + 0.15 * boughs) + 0.1 * leaves, crown.y * 0.65 + 0.35 * leaves);
}

/// Courses of blocks between cracks, as (how far they stand out, shade).
fn blocks(uv: vec2f, rows: i32, columns: i32, seed: i32) -> vec2f {
  let y = uv.y * f32(rows);
  let row = i32(floor(y));
  let shift = hash3(wrap(vec3i(row, 0, 0), rows), seed);
  let x = uv.x * f32(columns) + shift.x;
  let column = i32(floor(x));
  let h = hash3(vec3i(wrap(vec3i(column, 0, 0), columns).x, wrap(vec3i(row, 0, 0), rows).x, 1), seed);
  let inside = vec2f(fract(x), fract(y));
  let edge = min(min(inside.x, 1.0 - inside.x) * f32(rows) / f32(columns), min(inside.y, 1.0 - inside.y));
  return vec2f((0.35 * shift.y + 0.65 * h.x) * smoothstep(0.0, 0.16, edge), h.y);
}

/// Faces that broke off at an angle, as (how far they stand out, shade).
fn facets(uv: vec2f, cells: vec2i, seed: i32) -> vec2f {
  let p = uv * vec2f(cells);
  let i = vec2i(floor(p));
  var nearest = 9.0;
  var best = vec2f(0.0);
  for (var k = 0; k < 9; k++) {
    let cell = i + vec2i(k % 3 - 1, k / 3 - 1);
    let id = vec3i(wrap(vec3i(cell, 0), cells.x).x, wrap(vec3i(cell, 0), cells.y).y, 0);
    let h = hash3(id, seed);
    let g = hash3(id, seed + 1);
    let offset = p - vec2f(cell) - h.xy;
    let d = dot(offset, offset);
    if (d < nearest) {
      nearest = d;
      best = vec2f(0.25 + 0.5 * h.z + dot(offset, g.xy - 0.5) * 1.1, g.z);
    }
  }
  return best;
}

fn rock(uv: vec2f) -> vec2f {
  let at = vec3f(uv, 0.5);
  // Nothing in nature is straight.
  let q = uv + vec2f(perlin(at, 9, 81), perlin(at, 6, 82) * 0.7) * 0.05 + vec2f(perlin(at, 40, 83), perlin(at, 34, 84)) * 0.007;
  let beds = blocks(q, 9, 13, 85);
  let large = facets(q, vec2i(17, 11), 91);
  let small = facets(q, vec2i(60, 41), 93);
  let tiny = facets(q, vec2i(190, 150), 95);
  // Drawn out along the slope. The third dimension keeps the three repeats across the tile apart.
  let apart = 0.5 + 1.2 * perlin(at, 4, 88);
  let flutes = perlinFbm(vec3f(q.x * 3.0, q.y, apart), 4, 87);
  return vec2f(0.1 * beds.x + 0.32 * large.x + 0.17 * small.x + 0.07 * tiny.x + 0.6 * flutes - 0.15,
    0.4 * large.y + 0.35 * small.y + 0.25 * tiny.y);
}

fn looseGround(uv: vec2f) -> vec2f {
  let bent = uv + vec2f(perlin(vec3f(uv, 0.5), 150, 91), perlin(vec3f(uv, 0.5), 150, 92)) * 0.004;
  let large = domes(bent, 27, 0.3, 93);
  let middle = domes(bent, 64, 0.35, 95) * vec2f(0.5, 1.0);
  let small = domes(bent, 130, 0.2, 97) * vec2f(0.22, 1.0);
  var stone = select(middle, large, large.x > middle.x);
  stone = select(small, stone, stone.x > small.x);
  return vec2f(stone.x * 0.85 + 0.15 * perlinFbm(vec3f(uv, 0.5), 60, 99), mix(perlinFbm(vec3f(uv, 0.5), 110, 98), stone.y, step(0.01, stone.x)));
}

fn groundTexel(uv: vec2f, layer: u32) -> vec2f {
  switch layer {
    case 0u: { return crowns(uv); }
    case 1u: { return rock(uv); }
    default: { return looseGround(uv); }
  }
}

@compute @workgroup_size(8, 8)
fn bakeGround(@builtin(global_invocation_id) at: vec3u) {
  let id = at + bakeFrom.xyz;
  let uv = (vec2f(id.xy) + 0.5) / TILE_SIZE;
  let e = 1.0 / TILE_SIZE;
  // Called in one place, all of this compiles in a third of the time.
  var texels: array<vec2f, 3>;
  for (var i = 0u; i < 3u; i++) {
    texels[i] = groundTexel(fract(uv + e * vec2f(vec2u(i & 1u, i >> 1u))), id.z);
  }
  let here = texels[0];
  let slope = vec2f(texels[1].x, texels[2].x) - here.x;
  textureStore(groundOut, id.xy, id.z, vec4f(here, slope * 4.0 + 0.5));
}

@compute @workgroup_size(8, 8)
fn downsampleGround(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2f(textureDimensions(groundOut));
  textureStore(groundOut, id.xy, id.z,
    textureSampleLevel(groundMip, linearRepeat, (vec2f(id.xy) + 0.5) / size, id.z, 0.0));
}
