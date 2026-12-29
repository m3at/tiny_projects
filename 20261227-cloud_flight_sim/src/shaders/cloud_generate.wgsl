// Fills clipmap bricks with procedurally placed cumulus. Every cloud is a cluster of leaning turrets
// on a flat base, hashed from its grid cell, so the field is infinite and any brick can be
// regenerated in isolation.

var clipOut: texture_storage_3d<rgba8unorm, write>;

const BRICK = 16u;
// Direction of the wind, as in renderer.ts.
const WIND = vec2f(0.9436, 0.3312);

/// Regional weather: 0 is clear sky, 1 is densely packed with cloud.
fn weather(xz: vec2f) -> f32 {
  let n = 0.6 * valueNoise(xz / 23000.0, 101) + 0.4 * valueNoise(xz / 9000.0, 102);
  // Air rises in rolls along the wind, which line clouds up in streets.
  let roll = dot(xz, turned(WIND)) / 5200.0 + 1.2 * valueNoise(xz / 14000.0, 105);
  // The great storm has drawn in all the moist air around it.
  let toStorm = length(xz - frame.cirrusCamera * 1000.0 - frame.tempest.xy);
  // Only some scud is left in its eye.
  let drained = mix(0.3, 1.2, smoothstep(3500.0, 6000.0, toStorm)) * falloff(55000.0, 110000.0, toStorm);
  return saturate((n - 0.5) * 1.8 + 0.24 * cos(2.0 * PI * roll) + frame.coverage - drained);
}

struct Envelope {
  distance: f32,
  amplitude: f32,
}

/// Joins them by where their billows end, so that nothing sticks out of the distance to that.
fn addLobe(e: ptr<function, Envelope>, core: f32, blend: f32, amplitude: f32) {
  let d = core - amplitude * ENVELOPE_REACH;
  let w = saturate(0.5 + 0.5 * ((*e).distance - d) / blend);
  (*e).amplitude = mix((*e).amplitude, amplitude, w);
  // A smooth minimum.
  (*e).distance = mix((*e).distance, d, w) - blend * w * (1.0 - w);
}

/// What all voxels of a column share about one cloud nearby.
struct Cumulus {
  cell: vec2i,
  // Horizontal position relative to the centre, in metres, turned so that x is downwind.
  offset: vec2f,
  radius: f32,
  tower: f32,
  // Radius of a circle that holds it with its billows.
  reach: f32,
  // From 1, boiling, to 0, dissolving.
  vigour: f32,
  // Height of its foot above the condensation level, which clouds leave as they dissolve.
  lift: f32,
  seed: i32,
  turrets: i32,
}

const MAX_CUMULUS = 27;
/// Some compilers for Adreno GPUs crash on large local arrays outside of a struct (https://crbug.com/595619212).
struct Found {
  count: i32,
  clouds: array<Cumulus, MAX_CUMULUS>,
}
// Nothing beyond the 3x3 neighbourhood of cells is considered, which bounds the reported gap.
const MAX_GAP = 800.0;
// How far clouds lean over per metre of height, as the wind grows with it.
const LEAN = 0.22;

// Populations of clouds, each on a jittered grid of its own.
const LARGE = 0;
const SMALL = 1;
const SCRAPS = 2;
const SPACING = array(6400.0, 2100.0, 1050.0);

fn findCumulus(found: ptr<function, Found>, xz: vec2f, base: f32, population: i32) {
  let spacing = SPACING[population];
  let seed = 11 + 12 * population;
  let home = vec2i(floor(xz / spacing));
  for (var i = 0; i < 9; i++) {
    let cell = home + vec2i(i % 3 - 1, i / 3 - 1);
    let h = hash22(cell, seed);
    let centre = (vec2f(cell) + 0.5 + (h.xy - 0.5) * 0.7) * spacing;
    var presence = weather(centre);
    // The small ones keep company.
    if (population != LARGE) { presence *= mix(0.3, 1.6, valueNoise(centre / 3300.0, 106)); }
    let strength = select(
      smoothstep(0.0, 0.3, presence * 1.1 - h.z),
      smoothstep(0.0, 0.35, presence - 0.25 - 0.75 * h.z), population == LARGE);
    if (strength <= 0.02) { continue; }
    let g = hash22(cell, seed + 1);
    var size = mix(0.12, 0.3, g.x * g.x);
    var tall = mix(0.9, 2.5, g.y * strength) + frame.storm * 0.8;
    var vigour = mix(0.55, 1.0, strength);
    var turrets = 9;
    if (population != LARGE) {
      size = mix(0.09, 0.3, g.x * g.x * g.x);
      tall = mix(0.2, 1.3, g.y * g.y);
      vigour = mix(0.2, 1.0, g.z);
      size *= mix(0.6, 1.0, vigour);
      turrets = 3;
    }
    let radius = spacing * size * mix(0.55, 1.0, strength);
    let lift = 1.2 * radius * falloff(0.1, 0.45, vigour);
    let q = xz - centre;
    let tower = min(radius * tall, CLOUD_HEIGHT - base - radius);
    let reach = 2.9 * radius + LEAN * (tower + lift);
    if (length(q) - reach > MAX_GAP) { continue; }
    let offset = vec2f(dot(q, WIND), dot(q, turned(WIND)));
    (*found).clouds[(*found).count] = Cumulus(cell, offset, radius, tower, reach, vigour, lift, seed, turrets);
    (*found).count += 1;
  }
}

/// Adds a cloud at a height above the condensation level.
fn addCumulus(e: ptr<function, Envelope>, cloud: Cumulus, height: f32) {
  let radius = cloud.radius;
  let y = height - cloud.lift;
  // Skip clouds whose bounds are far beyond the nearest one found so far.
  if (length(cloud.offset) - cloud.reach > (*e).distance + radius * 0.3) { return; }
  // The lee side frays, the more the higher.
  let lee = smoothstep(0.4, 1.8, cloud.offset.x / radius);
  let amplitude = clamp(radius * 0.8, 60.0, 500.0) * cloud.vigour * mix(1.0, 0.2, lee);
  let p = vec3f(cloud.offset.x - LEAN * y, y, cloud.offset.y);

  // What has spread along the condensation level.
  let spread = p / vec3f(1.3, 0.42, 0.85);
  addLobe(e, (length(spread) - radius) * 0.42, radius * 0.25, amplitude);
  for (var j = 0; j < cloud.turrets; j++) {
    let wobble = hash22(cloud.cell * 7 + j, cloud.seed + 3);
    // Turrets are lower and slimmer the further they stand from the middle.
    let out = f32(j) / f32(cloud.turrets);
    let angle = 2.4 * f32(j) + 2.0 * wobble.x;
    let foot = radius * 1.3 * sqrt(out) * vec2f(1.2 * cos(angle), 0.8 * sin(angle));
    let top = cloud.tower * mix(1.05, 0.2, sqrt(out)) * mix(0.65, 1.0, wobble.y);
    let r = radius * mix(0.6, 0.34, out) * mix(0.8, 1.15, wobble.z);
    // They taper and drift apart as they rise, so that the crown breaks up.
    let rise = saturate(y / max(top, 1.0));
    let q = p - vec3f(foot.x * (1.0 + 0.45 * rise), rise * top, foot.y * (1.0 + 0.45 * rise));
    addLobe(e, (length(q) - r * mix(1.4, 0.55, rise)) * 0.85, r * 0.25, amplitude);
  }
}

/// Fills one column of voxels per invocation.
@compute @workgroup_size(8, 8)
fn generate(@builtin(global_invocation_id) id: vec3u) {
  let brick = bricks[id.x / BRICK];
  // Never so, but without a branch before it, a large array crashes them as well (https://crbug.com/593271721).
  if (brick.level > 31u) { return; }
  let voxel = VOXEL * f32(1u << brick.level);
  let column = brick.coord * i32(BRICK) + vec2i(vec2u(id.x % BRICK, id.y));
  let texel = vec2u(column & vec2i(255));
  let xz = (vec2f(column) + 0.5) * voxel;

  // The condensation level, where all bases lie.
  let base = 260.0 + 240.0 * valueNoise(xz / 17000.0, 103);
  var found: Found;
  findCumulus(&found, xz, base, LARGE);
  findCumulus(&found, xz, base, SMALL);
  findCumulus(&found, xz, base, SCRAPS);

  let slices = u32(CLIP_SIZE * 0.5) >> brick.level;
  let first = u32(CLIP_SIZE) - 2u * slices;
  for (var i = 0u; i < slices; i++) {
    let p = vec3f(xz.x, (f32(i) + 0.5) * voxel, xz.y);
    var e = Envelope(MAX_GAP, 60.0);
    for (var j = 0; j < found.count; j++) { addCumulus(&e, found.clouds[j], p.y - base); }

    // Mean density: how much of the voxel lies under the displaced surface.
    let relief = cumulusRelief(shapeAt(p / SHAPE_PERIOD, 0.0), e.amplitude);
    let d = max(e.distance + e.amplitude * (ENVELOPE_REACH - relief) - DETAIL_AMPLITUDE * 0.05, base - p.y);
    let blur = voxel * 0.7 + 24.0;
    let density = smoothstep(-blur * 0.5, blur, -d) * coreDensity(d, e.amplitude);
    let field = vec4f(e.distance, density, e.amplitude, p.y - base);
    textureStore(clipOut, vec3u(texel, first + i), packClip(field, brick.level));
  }
}
