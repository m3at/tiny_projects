// Bakes the two tiling displacement volumes that turn smooth cloud envelopes into cauliflower.

var shapeOut: texture_storage_3d<rgba8unorm, write>;
var detailOut: texture_storage_3d<rgba8unorm, write>;
var tileFrom: texture_3d<f32>;

/// Where the part of a texture begins that is baked at once.
var<uniform> bakeFrom: vec4u;

const NOISE_SIZE = 128.0;

fn hash3(p: vec3i, seed: i32) -> vec3f {
  var v = vec3u(p + vec3i(seed * 7919, seed * 104729, seed * 1299709)) * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> vec3u(16u);
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return vec3f(v >> vec3u(8u)) / 16777216.0;
}

/// Wraps a cell that is less than one period outside the tile.
fn wrap(p: vec3i, period: i32) -> vec3i {
  return p + select(vec3i(0), vec3i(period), p < vec3i(0)) - select(vec3i(0), vec3i(period), p >= vec3i(period));
}

fn worley(uvw: vec3f, period: i32, seed: i32) -> f32 {
  let p = uvw * f32(period);
  let cell = vec3i(floor(p));
  let f = fract(p);
  var nearest = 1.0;
  for (var z = -1; z <= 1; z++) {
    for (var y = -1; y <= 1; y++) {
      for (var x = -1; x <= 1; x++) {
        let o = vec3i(x, y, z);
        let d = vec3f(o) + hash3(wrap(cell + o, period), seed) - f;
        nearest = min(nearest, dot(d, d));
      }
    }
  }
  return nearest;
}

fn perlin(uvw: vec3f, period: i32, seed: i32) -> f32 {
  let p = uvw * f32(period);
  let cell = vec3i(floor(p));
  let f = fract(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  var sum = 0.0;
  for (var i = 0; i < 8; i++) {
    let o = vec3i(i & 1, (i >> 1u) & 1, (i >> 2u) & 1);
    let g = hash3(wrap(cell + o, period), seed) * 2.0 - 1.0;
    let w = mix(1.0 - u, u, vec3f(o));
    sum += w.x * w.y * w.z * dot(g, f - vec3f(o));
  }
  return sum;
}

fn perlinFbm(uvw: vec3f, period: i32, seed: i32) -> f32 {
  return saturate(0.5 + 0.9 * (perlin(uvw, period, seed) + 0.5 * perlin(uvw, period * 2, seed + 1) +
    0.25 * perlin(uvw, period * 4, seed + 2)));
}

/// Rounded bumps separated by creases: each worley cell contributes a dome.
fn billows(uvw: vec3f, period: i32, seed: i32, octaves: i32) -> f32 {
  var sum = 0.0;
  var weight = 0.0;
  var amplitude = 1.0;
  for (var i = 0; i < octaves; i++) {
    sum += amplitude * (1.0 - worley(uvw, period << u32(i), seed + i));
    weight += amplitude;
    amplitude *= 0.55;
  }
  return saturate((sum / weight - 0.35) / 0.65);
}

fn warp(uvw: vec3f, period: i32, seed: i32) -> vec3f {
  return vec3f(perlin(uvw, period, seed), perlin(uvw, period, seed + 1), perlin(uvw, period, seed + 2));
}

@compute @workgroup_size(8, 8)
fn bakeTiles(@builtin(global_invocation_id) at: vec3u) {
  let id = at + bakeFrom.xyz;
  let uvw = (vec3f(id) + 0.5) / NOISE_SIZE;
  let shapeWarp = warp(uvw, 4, 40) * 0.05;
  textureStore(shapeOut, id, vec4f(
    billows(uvw + shapeWarp, 5, 1, 3), perlinFbm(uvw, 4, 11),
    billows(uvw - shapeWarp, 9, 5, 2), perlinFbm(uvw, 8, 17)));

  let detailWarp = warp(uvw, 5, 50) * 0.06;
  let wisps = 1.0 - abs(perlinFbm(uvw + detailWarp * 2.0, 6, 21) * 2.0 - 1.0);
  textureStore(detailOut, id, vec4f(
    billows(uvw + detailWarp, 5, 23, 4), wisps, perlinFbm(uvw, 5, 31), perlinFbm(uvw, 5, 37)));
}

@compute @workgroup_size(8, 8)
fn downsampleTile(@builtin(global_invocation_id) id: vec3u) {
  let size = vec3f(textureDimensions(detailOut));
  textureStore(detailOut, id, textureSampleLevel(tileFrom, linearRepeat, (vec3f(id) + 0.5) / size, 0.0));
}
