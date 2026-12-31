// Models the clouds around the anchor: clusters of turrets on flat bases, some placed by hand and others strewn at
// random, as distances that noise then folds into billows. After the clouds of ../20261227-cloud_flight_sim.

struct Slab {
  // Texels of the volume at which a part of the work begins.
  origin: vec3u,
  level: u32,
  // Towards the brightest light: east, up, north.
  light: vec3f,
  // Whether the towers of the morning have grown, see heroes.ts.
  grown: u32,
}

var<uniform> slab: Slab;
var fieldOut: texture_storage_3d<rgba8unorm, write>;
var lightOut: texture_storage_3d<rgba16float, write>;
var shapeNoise: texture_3d<f32>;

fn random4(cell: vec2i, seed: i32) -> vec4f {
  let v = latticeHash(vec3i(cell, seed));
  return vec4f(vec4u(v, v.x * 747796405u + v.y) >> vec4u(8u)) / 16777216.0;
}

/// Smooth noise from 0 to 1.
fn noise2(p: vec2f, seed: i32) -> f32 {
  let cell = vec2i(floor(p));
  let f = p - floor(p);
  let u = f * f * (3.0 - 2.0 * f);
  let bottom = mix(random4(cell, seed).x, random4(cell + vec2i(1, 0), seed).x, u.x);
  let top = mix(random4(cell + vec2i(0, 1), seed).x, random4(cell + vec2i(1, 1), seed).x, u.x);
  return mix(bottom, top, u.y);
}

/// How far clouds lean over per metre of height.
const LEAN = 0.16;
const BASE = 270.0;

struct Envelope { distance: f32, amplitude: f32 }

/// Joins lobes by where their billows end, so that nothing sticks out of the distance to that.
fn addLobe(e: ptr<function, Envelope>, core: f32, blend: f32, amplitude: f32) {
  let d = core - amplitude * 0.54;
  let w = saturate(0.5 + 0.5 * ((*e).distance - d) / blend);
  (*e).amplitude = mix((*e).amplitude, amplitude, w);
  (*e).distance = mix((*e).distance, d, w) - blend * w * (1.0 - w);
}

struct Cumulus {
  // Relative to the centre, turned so that x is downwind.
  offset: vec2f,
  radius: f32,
  tower: f32,
  reach: f32,
  // From 1, boiling, to 0, dissolving.
  vigour: f32,
  lift: f32,
  cell: vec2i,
  seed: i32,
  turrets: i32,
}

const MAX_CUMULUS = 36;
struct Found { count: i32, clouds: array<Cumulus, MAX_CUMULUS> }

fn findCumulus(found: ptr<function, Found>, q: vec2f, gap: f32, population: i32) {
  var spacings = HEAP_SPACING;
  let home = vec2i(floor(q * 1e-3 / spacings[population]));
  for (var i = 0; i < 9; i++) {
    let cell = home + vec2i(i % 3 - 1, i / 3 - 1);
    // Beyond that, it would be left out in any case.
    let heap = heapIn(cell, population, q * 1e-3, 1e3);
    if (heap.radius == 0.0) { continue; }
    let centre = heap.centre * 1000.0;
    let radius = heap.radius * 1000.0;
    let away = length(centre);
    // The tether has a way through, and nothing but those placed by hand rises high above the horizon.
    let highest = select(0.055, 0.17, slab.grown == 1u);
    if (away < select(16000.0, 500.0, slab.grown == 1u) + 1.9 * radius || (0.6 * radius + heap.tower * 1000.0 > highest * away && population < 3)) { continue; }
    let lift = 1.2 * radius * falloff(0.1, 0.45, heap.vigour);
    let tower = heap.tower * 1000.0;
    addFound(found, q - centre, radius, tower, 3.2 * radius + min(0.45 * radius, 750.0) + LEAN * (tower + lift), heap.vigour, lift, cell, 11 + 12 * population, select(3, 9, population < 2), gap);
  }
}

fn addFound(found: ptr<function, Found>, q: vec2f, radius: f32, tower: f32, reach: f32, vigour: f32, lift: f32, cell: vec2i, seed: i32, turrets: i32, gap: f32) {
  if (length(q) - reach > gap || (*found).count >= MAX_CUMULUS) { return; }
  let offset = vec2f(dot(q, TRADE_WIND), dot(q, vec2f(-TRADE_WIND.y, TRADE_WIND.x)));
  (*found).clouds[(*found).count] = Cumulus(offset, radius, tower, reach, vigour, lift, cell, seed, turrets);
  (*found).count += 1;
}

fn addCumulus(e: ptr<function, Envelope>, cloud: Cumulus, height: f32) {
  let radius = cloud.radius;
  let y = height - cloud.lift;
  if (length(cloud.offset) - cloud.reach > (*e).distance + radius * 0.3) { return; }
  // The lee side frays, the more the higher.
  let lee = smoothstep(0.6, 2.0, cloud.offset.x / radius);
  let amplitude = clamp(radius * 0.8, 60.0, 500.0) * cloud.vigour * mix(1.0, 0.3, lee);
  // High towers lean less for their height.
  let lean = LEAN * min(1.0, 3000.0 / max(cloud.tower, 1.0));
  let p = vec3f(cloud.offset.x - lean * y, y, cloud.offset.y);

  if (cloud.vigour < 0.5) {
    // A scrap: a few flat shreds side by side, at slightly different heights.
    for (var j = 0; j < 4; j++) {
      let r = random4(cloud.cell * 5 + j, cloud.seed + 9);
      let size = radius * mix(0.45, 1.0, r.z);
      let d = p - vec3f((r.x - 0.5) * 3.2 * radius, (r.w - 0.3) * 0.35 * radius, (r.y - 0.5) * 2.0 * radius);
      addLobe(e, (length(d / vec3f(1.6, 0.3, 0.8)) - size) * 0.3, 0.15 * size, 24.0 + 30.0 * r.w);
    }
    return;
  }
  // What has spread along the condensation level.
  let spread = p / vec3f(1.3, 0.42, 0.85);
  addLobe(e, (length(spread) - radius) * 0.42, radius * 0.25, amplitude);
  for (var j = 0; j < cloud.turrets; j++) {
    let wobble = random4(cloud.cell * 7 + j, cloud.seed + 3);
    let out = f32(j) / f32(cloud.turrets);
    let angle = 2.4 * f32(j) + 2.0 * wobble.x;
    let foot = radius * 1.3 * sqrt(out) * vec2f(1.2 * cos(angle), 0.8 * sin(angle));
    let top = cloud.tower * mix(1.05, 0.22, pow(out, 0.7)) * mix(0.6, 1.0, wobble.y);
    let r = radius * mix(0.7, 0.4, out) * mix(0.8, 1.2, wobble.z);
    let rise = saturate(y / max(top, 1.0));
    // Turrets wind their way up and swell again at the crown.
    let sway = 0.2 * r * vec2f(sin(5.0 * rise + 6.0 * wobble.x), cos(4.0 * rise + 6.0 * wobble.w));
    let drift = foot * (1.0 + 0.25 * rise) + sway;
    let q = p - vec3f(drift.x, rise * top, drift.y);
    let width = mix(1.4, 0.82, smoothstep(0.0, 0.75, rise)) + 0.2 * smoothstep(0.7, 1.0, rise);
    addLobe(e, (length(q) - r * width) * 0.85, r * 0.25, amplitude);
  }
}

/// A great cloud: a broad mound with domes all over it, each wider than the step it makes, and a crown of three.
fn addCongestus(e: ptr<function, Envelope>, hero: vec4f, q: vec2f, y: f32, index: i32, gap: f32) {
  let radius = hero.z;
  let top = hero.w;
  let away = q - hero.xy;
  if (length(away) - 2.3 * radius - 700.0 > min(gap, (*e).distance + 0.3 * radius)) { return; }
  let amplitude = clamp(0.36 * radius, 160.0, 500.0);
  // The wind leans it a little, all of it alike.
  let o = away - TRADE_WIND * 0.1 * y;
  let p = vec3f(dot(o, TRADE_WIND) / 1.18, y, dot(o, vec2f(-TRADE_WIND.y, TRADE_WIND.x)));
  let crown = 0.42 * radius;
  let rise = saturate(y / (top - crown));
  let body = radius * (1.0 - 0.56 * pow(rise, 1.25));
  let core = length(vec3f(p.x, max(y - (top - crown), 0.0), p.z)) - body;
  addLobe(e, core * 0.86, radius * 0.2, amplitude);
  // What has spread along the condensation level.
  addLobe(e, (length(p / vec3f(1.45, 0.34, 1.2)) - radius) * 0.34, radius * 0.2, 0.6 * amplitude);
  let domes = 15;
  for (var j = 0; j < domes; j++) {
    let r = random4(vec2i(index, j), 301);
    let high = f32(j) / f32(domes);
    let angle = 2.39996 * f32(j) + 0.9 * r.x + f32(index);
    let level = (top - crown) * (0.1 + 0.86 * high) * mix(0.85, 1.08, r.y);
    let at = radius * (1.0 - 0.56 * pow(saturate(level / (top - crown)), 1.25)) * mix(0.72, 1.02, r.z);
    let size = radius * mix(0.52, 0.34, high) * mix(0.8, 1.2, r.w);
    let d = p - vec3f(cos(angle) * at, level, sin(angle) * at);
    // Each stands on a foot of its own, or gaps would open below it.
    addLobe(e, (length(vec3f(d.x, select(d.y, d.y * 0.55, d.y < 0.0), d.z)) - size) * 0.9, 0.22 * size, amplitude);
  }
}

@compute @workgroup_size(8, 8)
fn cumulusMain(@builtin(global_invocation_id) id: vec3u) {
  let at = vec3u(id.xy + slab.origin.xy, 0u);
  let level = i32(slab.level);
  var levels = CUMULUS_LEVELS;
  let across = f32(textureDimensions(fieldOut).x);
  let voxel = levels[level].x * 1000.0 / across;
  let slices = u32(levels[level].y * across);
  let q = (vec2f(at.xy) + 0.5 - 0.5 * across) * voxel;
  // Nothing beyond the neighbouring cells is considered, which bounds the distances.
  let gap = 750.0 + 350.0 * f32(level);
  let base = BASE + 160.0 * noise2(q / 17000.0, 103) + 50.0 * noise2(q / 2600.0, 104);

  var found: Found;
  findCumulus(&found, q, gap, 0);
  findCumulus(&found, q, gap, 1);
  findCumulus(&found, q, gap, 2);
  if (level < 2) { findCumulus(&found, q, gap, 3); }

  var heroes = HEROES;
  let first = select(0, CALM_COUNT, slab.grown == 1u);
  let last = select(CALM_COUNT, HERO_COUNT, slab.grown == 1u);
  for (var i = 0u; i < slices; i++) {
    let height = (f32(i) + 0.5) * voxel;
    let p = vec3f(q.x, height, q.y);
    var e = Envelope(gap, 60.0);
    for (var j = first; j < last; j++) { addCongestus(&e, heroes[j], q, height - base, j, gap); }
    for (var j = 0; j < found.count; j++) { addCumulus(&e, found.clouds[j], height - base); }
    // Large folds of the great ones, which the billows are too small for.
    // The smaller a cloud, the shallower, or they would cut through its crown.
    let great = sq(smoothstep(390.0, 500.0, e.amplitude)) * smoothstep(400.0, 1500.0, height);
    let folds = textureSampleLevel(shapeNoise, linearRepeat, p / 11300.0, 1.0);
    let lesser = textureSampleLevel(shapeNoise, linearRepeat, p.zyx / 6100.0 + 0.3, 0.5);
    e.distance += great * (520.0 * (0.62 - folds.r) + 520.0 * (0.6 - lesser.r) + 260.0);
    // Scraps are torn, and have holes.
    let scrap = 1.0 - smoothstep(52.0, 62.0, e.amplitude);
    if (scrap > 0.0 && e.distance < gap * 0.9) {
      let torn = textureSampleLevel(shapeNoise, linearRepeat, p * vec3f(1.0, 1.6, 1.0) / 2900.0, log2(max(voxel / 22.0, 1.0)));
      e.distance += scrap * (230.0 * (0.58 - torn.r) + 170.0 * (0.52 - torn.a));
    }

    // Mean density: how much of the voxel lies under the displaced surface.
    let shape = textureSampleLevel(shapeNoise, linearRepeat, p / 4096.0, log2(max(voxel / 32.0, 1.0)));
    let d = roundedMax(e.distance + e.amplitude * (0.54 - cumulusRelief(shape, e.amplitude)) - 4.0, base - height + 190.0 * (shape.g - 0.45), clamp(e.amplitude * 2.2, 60.0, 620.0));
    let blur = voxel * 0.7 + 24.0;
    let density = smoothstep(-blur * 0.5, blur, -d);
    let field = vec4f(e.distance, density, e.amplitude, height - base);
    let packed = (field - CUMULUS_LEAST * cumulusScale(level)) / (CUMULUS_RANGE * cumulusScale(level));
    textureStore(fieldOut, vec3u(at.xy, i + u32(levels[level].z * across)), packed);
  }
}

fn cumulusDensity(c: vec3f) -> f32 {
  if (c.y < 0.0 || c.y > 14000.0 || max(abs(c.x), abs(c.z)) > 61000.0) { return 0.0; }
  return textureSampleLevel(cumulusField, linearClamp, cumulusAt(c, cumulusLevel(c, 0.0)), 0.0).g;
}

fn depthAlong(c: vec3f, dir: vec3f, reach: f32, first: f32) -> f32 {
  var depth = 0.0;
  var before = 0.0;
  let steps = 26;
  for (var i = 0; i < steps; i++) {
    let next = first * (pow(1.0 + reach / first, f32(i + 1) / f32(steps)) - 1.0);
    let middle = 0.5 * (before + next);
    // The Earth curves away from level rays.
    let p = c + dir * middle + vec3f(0.0, middle * middle / 1.2756e7, 0.0);
    depth += cumulusDensity(p) * (next - before);
    before = next;
  }
  return depth * CUMULUS_EXTINCTION;
}

/// Marks the cells of `cumulusClear` that have clouds.
@compute @workgroup_size(8, 8)
fn cumulusMark(@builtin(global_invocation_id) id: vec3u) {
  let middle = (vec3f(id.xzy) + 0.5 - vec3f(0.5, 0.0, 0.5) * f32(textureDimensions(clearOut).x)) * CLEAR_CELL;
  var found = NOTHING;
  for (var i = 0; i < 8; i++) {
    let c = middle + (vec3f(vec3i(i & 1, (i >> 1u) & 1, i >> 2u)) - 0.5) * 0.5 * CLEAR_CELL;
    // The coarsest level has no scraps, which the next one has.
    let level = select(2, 1, max(abs(c.x), abs(c.z)) < 20400.0);
    let distance = textureSampleLevel(cumulusField, linearClamp, cumulusAt(c, level), 0.0).r * CUMULUS_RANGE.r * cumulusScale(level).r + CUMULUS_LEAST.r * cumulusScale(level).r;
    // Half the diagonal of what this looks for, and as much as folds may bend the distance over that.
    if (distance < 900.0) { found = 0.0; }
  }
  textureStore(clearOut, id, vec4f(found));
}

/// Half as fine as the field.
@compute @workgroup_size(8, 8)
fn cumulusLightMain(@builtin(global_invocation_id) id: vec3u) {
  let at = id + slab.origin;
  let level = i32(slab.level);
  var levels = CUMULUS_LEVELS;
  let across = f32(textureDimensions(cumulusField).x);
  let voxel = levels[level].x * 1000.0 / across;
  let slice = f32(at.z * 2u) + 1.0 - levels[level].z * across;
  let q = ((vec2f(at.xy) * 2.0 + 1.0) - 0.5 * across) * voxel;
  let c = vec3f(q.x, slice * voxel, q.y);
  let towards = slab.light;
  let reach = min(14000.0 / max(towards.y, 0.02), 52000.0);
  textureStore(lightOut, at, vec4f(depthAlong(c, towards, reach, voxel * 1.5),
    depthAlong(c, vec3f(0.0, 1.0, 0.0), 9000.0, voxel * 1.5), depthAlong(c, vec3f(0.0, -1.0, 0.0), c.y + 1.0, voxel * 1.5), 1.0));
}
