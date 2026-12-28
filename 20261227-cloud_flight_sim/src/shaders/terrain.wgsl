// Island heightfield lookups. Like the clouds, the terrain is a toroidal clipmap, one array layer
// per level: r = height above sea level (m), g = distance (m) to the nearest
// land, at least, or close to land and on it, minus the run per rise of the steepest climb around, ba = slope, uphill.

var terrainField: texture_2d_array<f32>;
// r = water that runs or falls, g = glow of lava nearby, 1 where it is molten, b = bare ash above 0.5 and
// spray of falling water below, r and g both 1 = limestone, a = how deep it lies between ridges, 0 where people have cleared
// the forest.
var terrainCover: texture_2d_array<f32>;

const TERRAIN_LEVELS = 7u;
const TERRAIN_SIZE = 1024.0;
const TERRAIN_TEXEL = 2.0;
const TERRAIN_RESIDENT = 470.0 * TERRAIN_TEXEL;
// Metres, on the finest level, within which that climb was looked for.
const TERRAIN_OUTLOOK = 320.0;
const TERRAIN_RANGE = 58000.0;
const TERRAIN_CEILING = 1600.0;
// Pixels per side of the tiles in approach.wgsl.
const APPROACH_TILE = 4.0;
// Texels along the sides of the blocks whose highest point is known, as a power of two, and blocks along a level.
const SUMMIT_BLOCK = 5u;
const SUMMIT_BLOCKS = 1024u >> SUMMIT_BLOCK;

/// What decides on what grows or lies somewhere.
struct Ground {
  // As in terrainCover, but without water on limestone.
  cover: vec4f,
  limestone: f32,
  ash: f32,
  // Noise.
  broad: vec4f,
  mottle: vec4f,
  // Height of the surroundings.
  wide: f32,
  // How rocky it is, and how wooded, before any threshold.
  rocky: f32,
  wooded: f32,
}

/// `world` is the point with its height above the sea, `steep` 1 - cos of its slope, and `texels` as in `detailAt`.
fn groundAt(p: vec2f, level: u32, world: vec3f, steep: f32, texels: f32) -> Ground {
  var cover = textureSampleLevel(terrainCover, linearRepeat, terrainAt(p, level), level, 0.0);
  let limestone = f32(cover.r * cover.g > 0.5);
  cover = vec4f(cover.rg * (1.0 - limestone), cover.ba);
  let broad = shapeAt(world / 2048.0, 0.0);
  let mottle = detailAt(world / 256.0, texels);
  let ash = max(2.0 * cover.b - 1.0, 0.0);
  let wide = sampleTerrain(p, min(level + 5u, TERRAIN_LEVELS - 1u)).r;
  return Ground(cover, limestone, ash, broad, mottle, wide,
    steep + (mottle.b - 0.5) * 0.3 + (0.5 - cover.a) * 0.16 + ash * 0.05,
    broad.g * 0.6 + mottle.a * 0.35 + (cover.a - 0.5) * 0.35 + falloff(0.0, 0.2, steep) * 0.1
      + falloff(1.0, 9.0, wide) * 0.25 - ash * 0.6 + 0.45 * limestone);
}

/// From the darkest leaves to the lightest.
fn leafColor(x: f32) -> vec3f { return mix(vec3f(0.013, 0.032, 0.009), vec3f(0.045, 0.066, 0.015), saturate(x)); }

/// Where a buffer of them has that of a block, whose coordinates may lie anywhere in the world.
fn summitAt(block: vec2i, level: u32) -> u32 {
  let slot = vec2u(block) % SUMMIT_BLOCKS;
  return (level * SUMMIT_BLOCKS + slot.y) * SUMMIT_BLOCKS + slot.x;
}

fn terrainLevel(p: vec2f) -> u32 {
  let extent = max(abs(p.x), abs(p.y));
  return u32(clamp(ceil(log2(max(extent, 1.0) / TERRAIN_RESIDENT)), 0.0, f32(TERRAIN_LEVELS - 1u)));
}

/// Metres around a point within which the steepest climb was looked for.
fn terrainOutlook(level: u32) -> f32 { return TERRAIN_OUTLOOK * f32(1u << level); }

fn terrainAt(p: vec2f, level: u32) -> vec2f {
  return (p + frame.worldCamera) / (TERRAIN_SIZE * TERRAIN_TEXEL * f32(1u << level));
}

fn sampleTerrain(p: vec2f, level: u32) -> vec4f {
  return textureSampleLevel(terrainField, linearRepeat, terrainAt(p, level), level, 0.0);
}

/// Metres above the sea of the land below a camera-relative point.
fn landHeight(p: vec3f) -> f32 { return sampleTerrain(p.xz, terrainLevel(p.xz)).r; }
