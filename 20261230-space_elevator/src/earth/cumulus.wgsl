// The clouds within 60 km of the anchor, as volumes in three nested levels, see cumulus.ts. All that never changes
// about them is computed once by cumulus_bake.wgsl. Lengths are in metres. Points are (east, height above
// CUMULUS_FLOOR, north), on the plane of the maps.
//
//   cumulusField: r = signed distance to what the billows never leave, g = mean density, b = amplitude of the billows,
//                 a = height above the bases
//   cumulusLight: r = optical depth towards the brightest light, g = to the zenith, b = to the ground

var cumulusField: texture_3d<f32>;
var cumulusLight: texture_3d<f32>;

/// Metres across the cells of `cumulusClear`, which has the squared distance to the nearest one with clouds, in cells.
const CLEAR_CELL = 960.0;
const CUMULUS_FLOOR = 500.0;
/// Kilometres across a level, slices in height, and the first of these in the texture, as shares of its width.
const CUMULUS_LEVELS = array(vec3f(10.24, 0.625, 0.0), vec3f(40.96, 0.34375, 0.625), vec3f(122.88, 0.125, 0.96875));
const CUMULUS_SLICES = 1.09375;
/// Half a voxel of the light, as a share of the width. Closer to its ends, a level would mix with the next.
const LOWEST_SLICE = 0.004;
/// Beyond, the weather map takes over.
const CUMULUS_REACH = 57000.0;
/// Range of what is stored in eight bits, for the finest level.
const CUMULUS_RANGE = vec4f(1640.0, 1.0, 510.0, 510.0);
const CUMULUS_LEAST = vec4f(-840.0, 0.0, 0.0, -300.0);
/// Optical depth per metre in the core.
const CUMULUS_EXTINCTION = 0.11;

fn cumulusLevel(c: vec3f, bias: f32) -> i32 {
  let extent = max(abs(c.x), abs(c.z)) * (1.0 + 0.015 * bias);
  if (extent < 4900.0 && c.y < 6200.0) { return 0; }
  return select(2, 1, extent < 19800.0);
}

/// How many times the range of the finest level a level has.
fn cumulusScale(level: i32) -> vec4f { return vec4f(f32(level + 1), 1.0, 1.0, f32(1 << u32(2 * level))); }

/// Where a level has a point. Voxels are cubes.
fn cumulusAt(c: vec3f, level: i32) -> vec3f {
  var levels = CUMULUS_LEVELS;
  let l = levels[level];
  let p = c / (l.x * 1000.0);
  let height = clamp(p.y, LOWEST_SLICE, l.y - LOWEST_SLICE) + l.z;
  return vec3f(vec2f(p.x, p.z) + 0.5, height / CUMULUS_SLICES);
}

fn cumulusLightAt(c: vec3f, bias: f32) -> vec3f {
  let extent = max(abs(c.x), abs(c.z));
  if (extent > 60000.0 || c.y > 14500.0) { return vec3f(0.0); }
  return textureSampleLevel(cumulusLight, linearClamp, cumulusAt(c, cumulusLevel(c, bias)), 0.0).rgb;
}

/// How much of the volumes is left. From above the air, their round heads would stand out from the field of small clouds
/// that fleece.wgsl draws.
fn cumulusShare() -> f32 { return falloff(7e4, 9.2e4, frame.altitude); }

/// Share of the light that passes clouds of an optical depth, much of it scattered forwards.
fn cumulusShade(depth: f32) -> f32 { return 0.85 * exp(-depth * 0.6) + 0.15 / (1.0 + 0.2 * depth); }

/// The larger of two distances, with the edge between them rounded over `k`.
fn roundedMax(a: f32, b: f32, k: f32) -> f32 {
  let h = max(k - abs(a - b), 0.0) / k;
  return max(a, b) + h * h * k * 0.25;
}

/// Displacement of the surface in units of the billows' amplitude. Small clouds have smaller billows.
fn cumulusRelief(shape: vec4f, amplitude: f32) -> f32 {
  return mix(shape.b - 0.52, 0.65 * shape.r + 0.45 * shape.b - 0.52, smoothstep(60.0, 240.0, amplitude));
}
