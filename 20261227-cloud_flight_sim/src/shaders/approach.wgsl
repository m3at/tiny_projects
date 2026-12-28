// For each tile of pixels, how far their rays may go before any of them can meet land, so that they can
// start there, and whether any may pass through a plume of the volcano.

@fragment
fn approachLand(@builtin(position) position: vec4f) -> @location(0) vec4f {
  let dir = viewRay(position.xy * APPROACH_TILE / frame.size);
  // Of the bundle of rays per metre of distance: half the diagonal of a tile, and the jitter.
  let spread = 1.42 * (0.5 * APPROACH_TILE + 0.6) * frame.pixelAngle;
  return vec4f(landAhead(dir, spread), f32(plumeAhead(dir, spread)), 0.0, 0.0);
}

// See terrain_generate.wgsl.
@group(0) @binding(49) var<storage, read> summits: array<u32>;

/// How far a sphere around `p` may reach up to which nothing rises as high as it is, which gets rays past
/// towers: from the slope at their foot alone they would be in reach of far higher ones.
fn overhead(p: vec3f, level: u32) -> f32 {
  let block = TERRAIN_TEXEL * f32(1u << (level + SUMMIT_BLOCK));
  let corner = vec2i(floor((p.xz + frame.worldCamera) / block - 0.5));
  var highest = 0u;
  for (var i = 0; i < 4; i++) {
    highest = max(highest, summits[summitAt(corner + vec2i(i & 1, i >> 1), level)]);
  }
  return min(altitudeAt(p) + 90.0 - 0.1 * f32(highest), 0.45 * block);
}

/// Infinite where all rays miss the land.
fn landAhead(dir: vec3f, spread: f32) -> f32 {
  let sea = intersectShell(normalize(dir + vec3f(0.0, spread, 0.0)), 0.0).x;
  let end = select(TERRAIN_RANGE, min(sea, TERRAIN_RANGE), sea > 0.0);
  var t = 0.0;
  for (var i = 0; i < 90; i++) {
    let p = dir * t;
    let altitude = altitudeAt(p);
    if (altitude > TERRAIN_CEILING && dir.y > spread) { return 1e9; }
    let grid = terrainLevel(p.xz);
    let field = sampleTerrain(p.xz, grid);
    // Radius of a sphere around the point that is clear of land.
    let run = -field.g;
    let cone = max(altitude - max(field.r, 0.0), 0.0) * run / sqrt(1.0 + run * run);
    let clear = max(max(altitude - TERRAIN_CEILING, overhead(p, grid)), select(min(cone, terrainOutlook(grid)), field.g, field.g > 0.0));
    let stride = (clear - spread * t) / (1.0 + spread);
    if (stride < 1.0 + 0.002 * t) { return t; }
    t += stride;
    if (t >= end) { return 1e9; }
  }
  return t;
}
