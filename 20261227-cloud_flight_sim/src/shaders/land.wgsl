// Ray casting and shading of the islands.

// Close-up detail, see land_tiles.wgsl.
@group(0) @binding(49) var groundTile: texture_2d_array<f32>;

const FOREST = 0u;
const ROCK = 1u;
const LOOSE = 2u;
const TILE_TEXELS = 1024.0;
// Extent of the tiles in metres, which divides WORLD_WRAP.
const TILE_PERIOD = array(256.0, 128.0, 128.0);
// How far crowns, blocks and stones stand out, in metres. The heightfield is the outside of them all.
const TILE_DEPTH = array(7.5, 4.5, 1.5);

/// Where a ray that is within an arch at `start` meets its rock, or as a negative distance where it comes out.
fn leaveArch(dir: vec3f, start: f32, end: f32, arch: i32) -> f32 {
  var t = start;
  var room = hollow(dir * t, arch).x;
  if (room < 0.1) { return t; }
  for (var i = 0; i < 40 && room > 0.1; i++) {
    t += max(0.8 * room, 0.3);
    if (t >= end) { return -t; }
    room = hollow(dir * t, arch).x;
  }
  let p = dir * t;
  return select(t, -t, altitudeAt(p) > landHeight(p));
}

/// Distance along the ray to the terrain, or -1. The ray can meet it between `start` and `end`.
fn castTerrain(dir: vec3f, start: f32, end: f32) -> f32 {
  var t = start;
  let level = length(dir.xz);
  var before = t;
  var above = 1.0;
  var overLand = false;
  for (var i = 0; i < 180; i++) {
    if (t >= end) { return -1.0; }
    let p = dir * t;
    let altitude = altitudeAt(p);
    if (altitude > TERRAIN_CEILING && dir.y > 0.0) { return -1.0; }
    let grid = terrainLevel(p.xz);
    let field = sampleTerrain(p.xz, grid);
    let clearance = altitude - field.r;
    if (clearance < 0.0) {
      // Close in on the crossing between the last two steps.
      var low = vec2f(before, above);
      var high = vec2f(t, clearance);
      for (var j = 0; j < 2; j++) {
        let mid = mix(low.x, high.x, low.y / (low.y - high.y));
        let q = dir * mid;
        let left = altitudeAt(q) - landHeight(q);
        if (left < 0.0) { high = vec2f(mid, left); } else { low = vec2f(mid, left); }
      }
      let hit = max(mix(low.x, high.x, low.y / (low.y - high.y)), 0.1);
      let arch = archAhead(dir * hit, vec3f(0.0));
      if (arch < 0) { return hit; }
      let left = leaveArch(dir, hit, end, arch);
      if (left > 0.0) { return left; }
      t = -left;
      before = t;
      above = 1.0;
      continue;
    }
    before = t;
    above = clearance;
    overLand = field.r > 0.0;
    // Rays that graze a slope get ever coarser steps, or they would run out and see through it.
    // Far away, where they could go on for tens of kilometres, a step may span a few pixels.
    let least = (1.0 + t * 0.0008 + 8.0 * sq(t / 9000.0)) * (1.0 + sq(max(f32(i) - 30.0, 0.0) / 40.0));
    // Nothing rises into this cone.
    let cone = (altitude - max(field.r, 0.0)) * -field.g / max(level + dir.y * field.g, 0.05);
    let free = select(min(cone, terrainOutlook(grid)), field.g, field.g > 0.0);
    // Close to the ground, on to where it would be if it went on as it does here.
    let sinking = dot(field.ba, dir.xz) - dir.y;
    let ahead = min(1.05 * clearance / max(sinking, 1e-3), 3.0 * TERRAIN_TEXEL * f32(1u << grid));
    t += max(max(free, least), ahead);
    // The last step ends on the water, where a low beach may just reach above it.
    if (t >= end && before < end - 0.1) { t = end - 0.05; }
  }
  // Still skimming a slope, unless it is more than about two pixels above it.
  return select(-1.0, t, overLand && above < 0.002 * t);
}

/// Soft shadows from the surrounding relief on a point of the ground or the sea with the given reach.
fn terrainShadow(p: vec3f, reach: f32, footprint: f32, noise: f32) -> f32 {
  var visible = 1.0;
  let level = length(frame.light.xz);
  // The steps are too long to show every crest, so they differ.
  let pace = 0.65 + 0.6 * noise;
  // Mostly the light comes in steeper than any slope around.
  let clear = -reach * frame.light.y > 1.2 * level;
  let arch = archAhead(p, frame.light);
  var t = select((12.0 + footprint * 2.0) * pace, terrainOutlook(terrainLevel(p.xz)), clear);
  for (var i = 0; i < 10; i++) {
    let q = p + frame.light * t;
    let altitude = altitudeAt(q);
    if (altitude > TERRAIN_CEILING) { break; }
    let grid = terrainLevel(q.xz);
    let field = sampleTerrain(q.xz, grid);
    var clearance = altitude - field.r;
    if (arch >= 0 && clearance < 0.05 * t) { clearance = max(clearance, hollow(q, arch).x); }
    visible = min(visible, 0.5 + 10.0 * clearance / t);
    if (visible <= 0.0) { return 0.0; }
    // Skips most of the cone that nothing rises into.
    let cone = 0.7 * clearance * -field.g / max(level + frame.light.y * field.g, 0.05);
    t += pace * max(0.32 * t, select(min(cone, terrainOutlook(grid)), field.g, field.g > 0.0));
  }
  return smoothstep(0.0, 1.0, visible);
}

/// How bright the flows are at a point relative to the crater. Long stretches have crusted over, and move on slowly.
fn vigour(at: vec2f) -> f32 {
  let r = length(at);
  let x = (r + 45.0 * sin(at.x / 61.0) + 45.0 * sin(at.y / 47.0) - frame.time) / 170.0;
  let broken = sin(x) + sin(1.73 * x + 1.0) + 0.7 * sin(4.1 * x);
  return mix(0.1, 1.3, max(smoothstep(-0.5, 1.0, broken), falloff(CRATER_RADIUS, 1.4 * CRATER_RADIUS, r)));
}

/// Molten rock at a point relative to the crater, as light and how much of the ground it covers: black
/// plates of crust that drift with the flow, bright where they part.
fn lava(at: vec2f, footprint: f32) -> vec4f {
  let r = length(at);
  let radius = frame.volcano.z;
  let bed = lavaDistance(at, frame.volcano.w, radius);
  // How far inside, in metres.
  var inside = -bed.y;
  var p = vec2f(bed.z + 300.0 * bed.w, r - frame.time * mix(5.0, 2.0, r / radius)) / vec2f(1.0, 1.7);
  var plates = 40.0;
  // Hottest at the vent and where fresh rock breaks open in the surf; surges travel down in between.
  var heat = 0.4 + 0.7 * exp(-(r - CRATER_RADIUS) / 500.0) + 0.6 * exp(-(radius - r) / 160.0) +
    0.28 * sin(r / 170.0 - frame.time * 0.25 + bed.w) + 0.12 * sin(r / 61.0 - frame.time * 0.4);
  heat *= vigour(at);
  var boiling = 0.0;
  if (r < CRATER_RADIUS) {
    // The lake turns over: plates drift from the fountain to the far shore.
    let vent = at - vec2f(-34.0, 22.0);
    inside = LAVA_LAKE_RADIUS - r;
    p = at + vec2f(0.9, 0.5) * frame.time + 5.0 * vec2f(sin(frame.time * 0.07 + at.y / 40.0), cos(frame.time * 0.06 + at.x / 40.0));
    plates = 90.0;
    heat = 0.75 + 0.25 * sin(frame.time * 0.3 + at.x / 50.0) * sin(at.y / 37.0);
    boiling = exp(-dot(vent, vent) / 500.0) + 0.5 * exp(-abs(inside - 3.0) / 3.0);
  }
  let covers = smoothstep(-0.5, 0.5, inside / max(footprint, 1.5));
  if (covers <= 0.0) { return vec4f(0.0); }
  let coarse = textureSampleLevel(detailTile, linearRepeat, vec3f(p / plates, frame.time * 0.004), log2(max(footprint * 128.0 / plates, 1.0)));
  let fine = textureSampleLevel(detailTile, linearRepeat, vec3f(p / plates * 3.0, 0.5), log2(max(footprint * 384.0 / plates, 1.0)));
  // Cracks that are too thin to see add up to an even glow.
  let seams = mix(smoothstep(0.8, 1.0, coarse.g + 0.1 * heat) + 0.4 * smoothstep(0.85, 1.05, fine.g + 0.1 * heat), 0.16, smoothstep(1.0, 4.0, footprint));
  // The middle of the stream is too fast for much of a crust.
  let core = 0.35 * smoothstep(2.0, 12.0, inside) * f32(r > CRATER_RADIUS) * coarse.a;
  let glow = heat * (seams + core * heat + 0.015) + boiling;
  // Hotter lava is brighter and yellower.
  return vec4f(moltenLight() * glow * vec3f(1.0, 0.35 + 0.65 * min(glow, 1.4), 0.25 + 0.75 * min(glow, 1.4)), covers);
}

fn shadeTerrain(dir: vec3f, distance: f32, noise: f32) -> vec3f {
  let p = dir * distance;
  let level = terrainLevel(p.xz);
  let footprint = distance * frame.pixelAngle;
  let field = sampleTerrain(p.xz, level);
  var height = field.r;
  let slope = field.ba;
  var up = normalize(vec3f(-slope.x, 1.0, -slope.y));
  var reach = field.g;
  // Rock below the surface can only be the wall or the roof of an arch.
  let deep = height - altitudeAt(p);
  let arch = select(-1, archAhead(p, vec3f(0.0)), deep > 1.5);
  var within = false;
  if (arch >= 0) {
    let wall = hollow(p, arch);
    within = abs(wall.x) < 1.5;
    if (within) {
      height -= deep;
      reach = 0.0;
      let along = frame.arches[arch].zw;
      up = normalize(vec3f(along.x * wall.w - along.y * wall.y, wall.z, along.y * wall.w + along.x * wall.y));
    }
  }
  var cover = textureSampleLevel(terrainCover, linearRepeat, terrainAt(p.xz, level), level, 0.0);
  let limestone = cover.r * cover.g > 0.5;
  if (limestone) { cover = vec4f(0.0, 0.0, cover.ba); }
  let world = vec3f(p.x + frame.worldCamera.x, height, p.z + frame.worldCamera.y);

  // What grows or lies here. Far away, where a pixel covers several materials, it is one of them at random.
  let broad = textureSampleLevel(shapeTile, linearRepeat, world / 2048.0, 0.0);
  let mottle = textureSampleLevel(detailTile, linearRepeat, world / 256.0, log2(max(footprint * 0.5, 1.0)));
  let either = 0.5 + 0.6 * (noise - 0.5) * smoothstep(0.5, 3.0, footprint);
  let steep = 1.0 - up.y;
  let ash = max(2.0 * cover.b - 1.0, 0.0);
  // Of the wider surroundings.
  let wide = sampleTerrain(p.xz, min(level + 5u, TERRAIN_LEVELS - 1u)).r;
  let rocky = smoothstep(0.27, 0.42, rockiness(steep, mottle, cover, ash) - 0.2 * f32(limestone) * smoothstep(5.0, 18.0, height));
  let beach = falloff(2.3, 3.1, height + (mottle.a - 0.5) * 1.2 + (broad.a - 0.5) * 1.6) * falloff(0.05, 0.16, steep) * max(falloff(8.0, 18.0, wide), max(ash, f32(limestone)));
  let wooded = smoothstep(0.33, 0.55, woodiness(steep, broad, mottle, cover, ash, wide, f32(limestone))) *
    smoothstep(0.02, 0.09, cover.a);
  // The edges of the forest follow its crowns.
  let crown = textureSampleLevel(groundTile, wavesSampler, world.xz / TILE_PERIOD[FOREST], FOREST, log2(max(footprint * 4.0, 1.0))).r - 0.5;
  var layer = select(LOOSE, FOREST, wooded + 0.9 * crown > either && beach < 0.5);
  if (rocky - 0.7 * crown > either) { layer = ROCK; }

  // Axes of the detail: across the ground, or along and up a rock face, turned to where it looks.
  var u = vec3f(1.0, 0.0, 0.0);
  var v = vec3f(0.0, 0.0, 1.0);
  if (layer == ROCK && up.y > -0.7 + 0.3 * (noise - 0.5)) {
    // Neighbouring turns, and wall and roof, blend at random.
    let turn = round(atan2(up.z, up.x) * 4.0 / PI + 0.4 * (noise - 0.5)) * PI / 4.0;
    u = vec3f(-sin(turn), 0.0, cos(turn));
    v = vec3f(0.0, 1.0, 0.0);
  }
  let period = TILE_PERIOD[layer];
  // Sand is almost smooth, and ash lies evenly.
  let depth = TILE_DEPTH[layer] * (1.0 - max(0.96 * beach, 0.7 * ash) * f32(layer == LOOSE));
  // How fast a ray sinks below the outside: trees stand upright, blocks stick out of the face.
  let axis = select(up, vec3f(0.0, 1.0, 0.0), layer == FOREST);
  let sinking = max(-dot(dir, up) / dot(up, axis), 0.12);
  let texels = footprint * (0.6 + 0.4 / sqrt(min(sinking, 1.0))) * TILE_TEXELS / period;
  // Blurs the sharp edges of rock, which would show the texels up close.
  let mip = log2(max(texels, select(1.0, 3.0, layer == ROCK)));
  var at = vec2f(dot(world, u), dot(world, v)) / period;
  let near = falloff(0.7, 2.2, footprint);
  if (near > 0.0) {
    // Look on into the gaps, down to the bottom of the detail.
    // Leaves are too thin for these steps.
    let blur = select(0.5, 1.7, layer == FOREST);
    let steps = clamp(ceil(3.0 * near / sinking), 3.0, 9.0);
    var stride = vec2f(dot(dir, u), dot(dir, v)) * near * depth / (sinking * period * steps);
    var drop = 1.0 / steps;
    at += stride * noise;
    var above = 1.0 - drop * noise;
    for (var i = 0; i < 16; i++) {
      let inside = above < textureSampleLevel(groundTile, wavesSampler, at, layer, mip + blur).r;
      if (inside || drop < 0.9 / steps) {
        // Halve the way back and forth, to end up on the surface.
        stride = stride * 0.5;
        drop *= 0.5;
        at += select(stride, -stride, inside);
        above += select(-drop, drop, inside);
        if (drop < 0.2 / steps) { break; }
      } else {
        at += stride;
        above -= drop;
      }
    }
  }
  let tile = textureSampleLevel(groundTile, wavesSampler, at, layer, mip);
  var bumps = (tile.ba - 0.5) * falloff(1.0, 4.0, footprint);
  // The same again, five times smaller, gives leaves to crowns and grain to stone.
  let close = falloff(0.12, 0.6, footprint);
  var grain = vec4f(0.5);
  if (close > 0.0) {
    grain = textureSampleLevel(groundTile, wavesSampler, at * 5.0 + 0.37, layer, log2(max(5.0 * texels, 1.0)));
    bumps += (grain.ba - 0.5) * 0.7 * close;
  }
  if (layer == ROCK) {
    // Rock looks alike at every scale, so far away larger copies take over.
    let large = smoothstep(0.4, 1.5, footprint) * falloff(4.0, 14.0, footprint);
    if (large > 0.0) {
      bumps += large * (textureSampleLevel(groundTile, wavesSampler, at / 4.0 + 0.21, layer, log2(max(texels / 4.0, 1.0))).ba - 0.5);
    }
    let huge = smoothstep(2.0, 8.0, footprint);
    if (huge > 0.0) {
      bumps += huge * (textureSampleLevel(groundTile, wavesSampler, at / 32.0 + 0.63, layer, log2(max(texels / 32.0, 1.0))).ba - 0.5);
    }
  }
  let relief = bumps * (0.25 * TILE_TEXELS / period * depth);
  var normal = normalize(up / dot(up, axis) - u * relief.x - v * relief.y);

  // What the detail shades itself.
  var sunny = 1.0;
  let rise = dot(frame.light, up) / dot(up, axis);
  if (near > 0.0 && rise > 0.0) {
    let reach = vec2f(dot(frame.light, u), dot(frame.light, v)) / period * depth;
    for (var i = 1.0; i < 3.0; i += 1.0) {
      let s = sq(i - noise) / 3.0;
      let over = textureSampleLevel(groundTile, wavesSampler, at + reach * s, layer, mip + 0.5).r - tile.r - rise * s;
      sunny = min(sunny, 1.0 - over * 7.0 / i);
    }
    sunny = mix(1.0, clamp(sunny, 0.1 * f32(layer == FOREST), 1.0), near);
  }

  let stony = smoothstep(0.1, 0.25, steep + ash * 0.1);
  var stone = vec3f(0.0);
  if (layer == ROCK || (layer == LOOSE && stony > 0.0 && tile.r > 0.22)) {
    // Beds of lava, tilted a little, some of them red with iron.
    let bedding = textureSampleLevel(detailTile, linearRepeat,
      vec3f(world.x / 1024.0, (world.y + 24.0 * mottle.a + 190.0 * broad.r) / 256.0 + world.x / 1638.4, world.z / 1024.0), log2(max(footprint, 1.0)));
    // Water leaves dark and rusty streaks down the faces, most of all in the gullies.
    let streaks = textureSampleLevel(detailTile, linearRepeat, world / vec3f(64.0, 1024.0, 64.0), log2(max(footprint * 2.0, 1.0)));
    let washed = smoothstep(0.35, 0.75, 0.55 * streaks.r + 0.5 * cover.a);
    stone = mix(vec3f(0.045, 0.041, 0.039), vec3f(0.15, 0.128, 0.108),
      clamp(mix(bedding.b * 1.6 - 0.45, 0.25, 0.75 * washed) + 0.5 * tile.g - 0.1, 0.0, 1.0));
    stone = mix(stone, vec3f(0.15, 0.075, 0.047), smoothstep(0.55, 0.85, bedding.a * 0.6 + streaks.g * 0.4) * 0.4);
    stone = mix(stone, vec3f(0.035, 0.033, 0.034), ash * 0.8);
    if (limestone) {
      // Pale where it broke off lately, ochre where water has seeped out, and stained black where it runs.
      stone = mix(vec3f(0.17, 0.165, 0.155), vec3f(0.42, 0.39, 0.34), clamp(bedding.b * 1.8 - 0.5 + 0.4 * tile.g, 0.0, 1.0));
      stone = mix(stone, vec3f(0.36, 0.2, 0.09), 0.75 * smoothstep(0.5, 0.75, 0.6 * streaks.a + 0.4 * bedding.a));
      stone *= mix(1.0, 0.22, smoothstep(0.5, 0.72, 0.7 * streaks.r + 0.3 * mottle.r + 0.3 * (tile.g - 0.5) - 0.12 * f32(within)));
    }
  }
  let leaf = leafColor(broad.b * 1.6 - 0.5 + (tile.g - 0.5) * 0.9);
  let meadow = mix(vec3f(0.042, 0.066, 0.017), vec3f(0.13, 0.115, 0.048), clamp(broad.a * 1.5 - 0.5 - cover.a * 0.4 + 0.4 * mottle.b, 0.0, 1.0));
  var albedo: vec3f;
  var leaves = 0.0;
  var open: f32;
  switch layer {
    case FOREST: {
      // On limestone this is the undergrowth below the trees of scatter.wgsl.
      albedo = leaf * (0.4 + 0.5 * mottle.r + 0.7 * tile.g) * select(1.0, 0.5, limestone);
      leaves = 1.0;
      open = 0.12 + 1.5 * sq(tile.r);
    }
    case ROCK: {
      open = 0.5 + 0.6 * tile.r;
      // Ferns and grass hold on to ledges.
      let ledge = smoothstep(0.35, 0.95, normal.y * 0.6 + up.y * 0.5 + (mottle.g + mottle.a - 1.0) * 0.5 + f32(limestone) * (0.7 * mottle.g - 0.08)) *
        (1.0 - ash) * smoothstep(3.0, 9.0, height - 5.0 * f32(limestone));
      albedo = mix(stone, select(meadow * vec3f(0.55, 0.6, 0.6), leaf, limestone), ledge * (0.6 + 0.4 * smoothstep(0.3, 0.6, grain.r)));
    }
    default: {
      open = mix(0.75 + 0.35 * tile.r, 1.0, beach);
      let loose = smoothstep(0.22, 0.3, tile.r) * (1.0 - ash);
      var soil = mix(meadow, vec3f(0.032, 0.029, 0.029) * (0.6 + 0.7 * tile.g) + vec3f(0.022, 0.005, 0.001) * smoothstep(500.0, 1500.0, height + 700.0 * (mottle.a + broad.a - 1.0)), ash);
      soil = mix(soil * (0.8 + 0.4 * mottle.r), mix(SAND, vec3f(0.07, 0.066, 0.064), smoothstep(0.0, 0.05, ash)), beach);
      // Boulders below cliffs and by the sea, bushes elsewhere.
      albedo = mix(soil, mix(leaf, stone, stony), loose * (1.0 - beach));
      // The last storm left a line of weed and driftwood.
      let wrack = 1.7 + (broad.a - 0.5) * 2.0;
      albedo *= 1.0 - 0.6 * beach * falloff(0.0, 0.16, abs(height - wrack) - 0.1 * mottle.r) * smoothstep(0.4, 0.6, tile.g + 0.3 * mottle.g) * falloff(0.5, 2.0, footprint);
    }
  }

  // The sea has dissolved a notch into limestone, whose roof keeps the light out.
  let notch = f32(limestone) * falloff(2.4, 3.4, height + 2.0 * (mottle.b - 0.5)) * smoothstep(0.2, 0.5, steep);
  open *= 1.0 - 0.6 * notch;
  sunny *= 1.0 - 0.7 * notch;
  // Rock that the waves reach is black and shines.
  let soaked = falloff(1.2, 3.8, height + 3.0 * (mottle.a - 0.5)) * (1.0 - beach);
  albedo *= 1.0 - 0.65 * soaked;

  // Rivers and pools, and water that falls white and breaks up on the ledges.
  let falling = smoothstep(0.25, 0.45, steep);
  var current = 0.0;
  if (cover.r > 0.1) {
    let strands = textureSampleLevel(detailTile, linearRepeat,
      vec3f(world.x / 32.0, (world.y + frame.time * 16.0) / 256.0, world.z / 32.0), log2(max(footprint * 2.0, 1.0)));
    let ledges = textureSampleLevel(detailTile, linearRepeat, vec3f(world.x / 256.0, world.y / 128.0, world.z / 256.0), log2(max(footprint, 1.0))).b;
    current = smoothstep(0.35, 0.7, cover.r + ((strands.r - 0.5) * 0.9 + (ledges - 0.4) * 0.7) * falling);
    let white = mix(0.1 * smoothstep(0.5, 0.8, strands.b), clamp(0.55 + 0.9 * (strands.r - 0.5) + 0.8 * (ledges - 0.4), 0.15, 1.0), falling);
    albedo = mix(albedo, mix(vec3f(0.02, 0.05, 0.045), vec3f(0.9), white), current);
    normal = normalize(mix(normal, up, 0.8 * current));
    open = mix(open, 1.0, current);
    leaves *= 1.0 - current;
  }

  // The great storm soaks the ground, and drives foam up the beaches.
  let gale = tempestWind(p);
  albedo *= 1.0 - 0.35 * gale;
  let swept = gale * falloff(2.0, 4.0, height + 2.0 * (mottle.g - 0.5));
  albedo = mix(albedo, vec3f(0.34, 0.37, 0.32) * (0.35 + 0.9 * mottle.r), 0.75 * swept);
  open = max(open, 0.9 * swept);

  // Valleys lie below their surroundings and see less sky.
  open *= clamp(0.85 + (height - wide) * 0.006, 0.35, 1.0) * (1.15 - 0.45 * cover.a);
  // Shares of the light of the sun that arrive by way of the water in an arch.
  var glimmer = 0.0;
  if (within) {
    // Walls light each other.
    open = mix(0.4, 1.0, archSky(p, arch)) * (0.4 + 0.8 * tile.r);
    let away = smoothstep(0.0, 0.3, -dot(up, frame.light));
    if (away > 0.0) {
      let mirror = p.xz + frame.light.xz * height / max(frame.light.y, 0.1);
      // Mostly near the mouths does the sun shine on it.
      let bright = smoothstep(0.1, 0.6, archSky(vec3f(mirror.x, 0.0, mirror.y), arch));
      glimmer = 0.07 * away * bright * caustics(mirror + frame.worldCamera, 4.0, max(footprint, 0.02 * height));
    }
  }
  let leafy = normalize(mix(normal, vec3f(0.0, 1.0, 0.0), 0.3 * leaves));
  let light = directLight(height);
  let above = light * cloudShadow(p) * ashShadow(p);
  let sunlight = above * terrainShadow(p, reach, footprint, noise) * sunny * (1.0 - aircraftCover(p, frame.light, 0.01));
  let direct = (sunlight * max(dot(leafy, frame.light), 0.0) + above * glimmer + lampLight(p)) / PI;
  // Steep ground faces other ground, much of it in the sun.
  let bounced = light * min(steep, 1.0) * (0.2 + max(frame.light.y, 0.0)) * 0.02;
  let sky = (mix(ambient.ground, skyOver(p), normal.y * 0.5 + 0.5) + bounced) * open;
  // Leaves let some light through when the sun is behind them.
  let backlight = sunlight * pow(max(dot(dir, frame.light), 0.0), 4.0) * 0.05 * leaves;
  albedo *= mix(1.0, 0.45 + 0.6 * grain.r + 0.5 * grain.g, close * (1.0 - 0.8 * beach));
  var color = albedo * (direct + sky + backlight);

  let shine = max(soaked, current * (1.0 - falling));
  if (shine > 0.0) {
    let half = normalize(frame.light - dir);
    let glint = 0.06 * pow(max(dot(normal, half), 0.0), 24.0);
    let bounce = reflect(dir, normal);
    let mirror = 0.02 + 0.6 * schlick(dot(bounce, normal));
    // What a cliff mirrors is more often another cliff than the sky.
    color += shine * (sunlight * glint + ambient.sky * mirror * smoothstep(0.0, 0.7, bounce.y) * open);
  }
  if (EVERYTHING && cover.g > 0.0) {
    // The glow of the lava on what is around it.
    let lake = vec3f(frame.volcano.x, craterRim(frame.volcano.z) - CRATER_DEPTH - altitudeAt(vec3f(0.0)), frame.volcano.y) - p;
    let r = length(lake.xz);
    let facing = mix(max(dot(normal, normalize(lake)), 0.0), 0.5 * vigour(-lake.xz), smoothstep(0.9 * CRATER_RADIUS, 1.5 * CRATER_RADIUS, r));
    color += moltenLight() * vec3f(1.0, 0.45, 0.35) * albedo * 2.5 * sq(cover.g) * facing * open;
    if (cover.g > 0.4) {
      let molten = lava(p.xz - frame.volcano.xy, footprint);
      color = mix(color, 0.3 * color + molten.rgb, molten.a);
    }
  }
  color = behindMist(color, p, cover.b, sunlight);
  if (height > 2.0 || beach < 0.05) { return color; }

  // The swash: a sheet of water with a foaming edge that runs up the sand and drains away.
  let wander = surfWander(world.xz);
  let edge = runUp(wander);
  let wet = falloff(0.75, 1.0, height);
  let sheet = falloff(edge - 0.06, edge, height);
  let foam = sheet * (0.35 + 0.6 * smoothstep(edge - 0.2, edge - 0.04, height));
  let bounce = reflect(dir, vec3f(0.0, 1.0, 0.0));
  let mirror = (0.02 + 0.98 * schlick(bounce.y)) * wet * mix(0.5, 1.0, sheet);
  let shining = mix(color * mix(1.0, WET, wet), mirroredBelowTempest(skyRadiance(bounce), p, bounce), mirror);
  return mix(shining, 0.7 * (direct + sky), 0.92 * lace(world.xz, foam, footprint));
}

/// The plumes of the volcano, as light and what they let through, up to `limit`.
fn plumes(dir: vec3f, limit: f32, noise: f32) -> vec4f {
  var light = vec3f(0.0);
  var through = 1.0;
  for (var i = 0; i < PLUMES; i++) {
    let plume = plume(i);
    let near = nearestOnPlume(dir, plume);
    let t = dot(near, dir);
    let reach = plume.width.y;
    if (t < -reach || length(dir * t - near) > reach) { continue; }
    let start = max(t - reach, 0.0);
    let stride = (min(t + reach, limit) - start) / 10.0;
    if (stride <= 0.0) { continue; }
    let fountain = i == PLUMES - 1;
    let sea = i == 0;
    let sun = directLight(100.0) * cloudShadow(near);
    for (var j = 0; j < 10; j++) {
      let q = dir * (start + stride * (f32(j) + noise));
      let up = dot(q - plume.foot, plume.axis) / dot(plume.axis, plume.axis);
      let width = mix(plume.width.x, plume.width.y, max(up, 0.0));
      let inside = 1.0 - length(q - plume.foot - plume.axis * up) / width;
      if (inside <= 0.0) { continue; }
      let at = vec3f(q.x + frame.worldCamera.x, q.y + frame.altitude, q.z + frame.worldCamera.y);
      if (fountain) {
        // Clots of lava, thrown up and falling back.
        let clots = textureSampleLevel(detailTile, linearRepeat, vec3f(at.x, at.y - 22.0 * frame.time, at.z) / 32.0, 0.0);
        let share = through * (1.0 - exp(-max(inside + clots.r - 0.85, 0.0) * falloff(0.3, 1.0, up) * stride * 0.5));
        light += share * moltenLight() * vec3f(1.6, 1.3, 1.0) * (1.3 - up);
        through -= share;
        continue;
      }
      let billow = textureSampleLevel(detailTile, linearRepeat, (at - plume.axis * frame.time * 0.03) / 128.0, 0.0).r;
      let density = max(inside * 1.6 + billow - 0.95, 0.0) * falloff(0.35, 1.0, up) * smoothstep(-0.05, 0.03, up) * select(0.007, 0.05, sea);
      let share = through * (1.0 - exp(-density * stride));
      // Fumes are bluish and take light away.
      light += share * select(vec3f(0.5, 0.52, 0.58), vec3f(1.0), sea) *
        (sun * (0.06 + 0.12 * inside * billow) + mix(ambient.ground, ambient.sky, 0.4 + 0.6 * billow) +
        moltenLight() * vec3f(0.3, 0.2, 0.15) * exp(-up * 14.0));
      through -= share;
    }
  }
  return vec4f(light, through);
}
