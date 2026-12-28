// Fills terrain bricks with an endless archipelago (islands.wgsl): islands carved by water, volcanoes,
// atolls, and fields of limestone towers.
//
// An island starts as a smooth mass, whose slope is known. Water then cuts gullies down that slope,
// finer ones into the flanks of the last, which yields knife ridges, fluted cliffs and branching
// valleys without simulating anything.

// Height in 16 bits, distance to the shore in 15, and whether towers stand here, of bricks with some of
// their surroundings.
@group(0) @binding(37) var<storage, read_write> raw: array<u32>;
// Decimetres from the sea floor to the highest point of each block, see summitAt.
@group(0) @binding(49) var<storage, read_write> summits: array<atomic<u32>>;
@group(0) @binding(47) var coverOut: texture_storage_2d_array<rgba8unorm, write>;
@group(0) @binding(36) var fieldOut: texture_storage_2d_array<rgba16float, write>;
// The field two levels up, which is resident well beyond the bricks of this one.
@group(0) @binding(46) var wider: texture_2d_array<f32>;

const TERRAIN_BRICK = 64u;
const RIM = 4u;
const RAW_SIZE = TERRAIN_BRICK + 2u * RIM;
const SEA_FLOOR = -90.0;
// In place of a level, for single points whose height the CPU asks for (see survey.ts).
const SURVEY = 99u;

/// A height with its gradient, which points uphill.
struct Relief {
  height: f32,
  slope: vec2f,
}

struct Ground {
  height: f32,
  // Distance in metres to the nearest land, at least.
  shore: f32,
  cover: vec4f,
}

/// The higher of two reliefs, blended where they are within `soft` metres of each other.
fn higher(a: Relief, b: Relief, soft: f32) -> Relief {
  let t = clamp(0.5 + 0.5 * (a.height - b.height) / soft, 0.0, 1.0);
  return Relief(mix(b.height, a.height, t) + soft * t * (1.0 - t), mix(b.slope, a.slope, t));
}

/// Gradient noise with its derivatives.
fn gradientNoise(p: vec2f, seed: i32) -> vec3f {
  let i = vec2i(floor(p));
  let f = fract(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  let ga = hash22(i, seed).xy * 2.0 - 1.0;
  let gb = hash22(i + vec2i(1, 0), seed).xy * 2.0 - 1.0;
  let gc = hash22(i + vec2i(0, 1), seed).xy * 2.0 - 1.0;
  let gd = hash22(i + vec2i(1, 1), seed).xy * 2.0 - 1.0;
  let a = dot(ga, f);
  let b = dot(gb, f - vec2f(1.0, 0.0));
  let c = dot(gc, f - vec2f(0.0, 1.0));
  let d = dot(gd, f - vec2f(1.0, 1.0));
  let value = a + u.x * (b - a) + u.y * (c - a) + u.x * u.y * (a - b - c + d);
  let gradient = ga + u.x * (gb - ga) + u.y * (gc - ga) + u.x * u.y * (ga - gb - gc + gd) +
    du * (u.yx * (a - b - c + d) + vec2f(b, c) - a);
  return vec3f(value, gradient);
}

/// Stripes across `side`, a unit vector, about one per unit of length: cosine, which is 1 on ridges and
/// -1 in gullies, and sine of their phase. Every cell has a phase of its own, so stripes merge and fork.
fn stripes(p: vec2f, side: vec2f, seed: i32) -> vec2f {
  let i = vec2i(floor(p));
  let f = fract(p);
  var sum = vec2f(0.0);
  for (var k = 0; k < 9; k++) {
    let o = vec2i(k % 3 - 1, k / 3 - 1);
    let offset = f - vec2f(o) - 0.25 - 0.5 * hash22(i + o, seed).xy;
    let phase = 2.0 * PI * dot(offset, side);
    sum += sq(max(1.0 - 0.64 * dot(offset, offset), 0.0)) * vec2f(cos(phase), sin(phase));
  }
  return sum / (length(sum) + 0.2);
}

/// Gullies about `width` metres apart that run along `fall`, a gradient, `strength` times as deep as is natural.
/// `cut` grows from 0 on the ridges to 1 at the bottom of the gullies.
struct Gullies {
  relief: Relief,
  // Where water runs next.
  fall: vec2f,
  cut: f32,
}

fn cutGullies(uncut: Relief, fall: vec2f, p: vec2f, width: f32, strength: f32, seed: i32) -> Gullies {
  let steepness = length(fall);
  let side = vec2f(-fall.y, fall.x) / max(steepness, 1e-4);
  // Neither the distances between them nor their depths are even.
  let uneven = gradientNoise(p / (2.7 * width), seed);
  let s = stripes(p / width + 0.45 * uneven.yz, side, seed);
  let cut = sqrt(max(0.5 - 0.5 * s.x, 0.0) + 0.008);
  // Flat crests have no direction for water to run in.
  let depth = min(strength * (1.0 + 1.3 * uneven.x) * width * sq(steepness) / (0.15 + steepness + sq(steepness)), 0.8 * max(uncut.height - 16.0, 0.0));
  let flank = -side * depth * 0.5 * PI * s.y / (cut * width);
  return Gullies(Relief(uncut.height - depth * cut, uncut.slope + flank), fall + 0.3 * flank, cut);
}

/// Traits of a ridged island.
struct Traits {
  radius: f32,
  // Towards the harbour. The weather comes from the other side, and cuts it into cliffs.
  lee: vec2f,
  peak: f32,
  cliffs: f32,
  // 1 for a drowned crater.
  caldera: f32,
  // Height of the pass that crosses the island, and its direction and distance from the centre.
  saddle: f32,
  across: vec2f,
  offset: f32,
  // 1 with a barrier reef around it.
  reef: f32,
  // Share of the shallows that have rock towers.
  towers: f32,
  // Local noise that keeps shapes from being regular.
  wobble: f32,
}

fn traitsOf(island: Island) -> Traits {
  let r = fract(island.seed * vec4f(7.13, 11.7, 13.3, 17.9) + vec4f(0.0, 0.3, 0.6, 0.1));
  let caldera = step(island.seed.y, 0.24);
  let turn = island.harbour + (r.x - 0.5) * 0.7;
  return Traits(
    island.radius,
    vec2f(sin(island.harbour), -cos(island.harbour)),
    min(170.0 + island.radius * mix(0.32, 0.5, r.y), 1150.0),
    mix(0.45, 1.0, r.z),
    caldera,
    select(mix(50.0, 130.0, r.w), -14.0, r.w < 0.45 || caldera > 0.0),
    vec2f(sin(turn), -cos(turn)),
    mix(-0.12 - 0.2 * r.y, 0.0, caldera) * island.radius,
    step(0.4, r.y),
    max(r.z - 0.35, 0.0),
    0.0);
}

/// Where the land is, before anything is carved: 1 at the centre, 0 at the shore, negative at sea.
fn inland(q: vec2f, t: Traits) -> f32 {
  let around = 1.0 - length(q) / t.radius;
  // Two headlands curl around the harbour and get thinner towards the tip.
  let bay = vec2f(dot(q, t.lee) - t.radius - 90.0, dot(q, vec2f(-t.lee.y, t.lee.x)));
  let turn = abs(atan2(bay.y, bay.x)) + 0.5 * t.wobble;
  let reach = 30.0 + 150.0 * smoothstep(0.5, 1.5, turn);
  let headland = (reach + 60.0 * t.wobble - sqrt(sq(length(bay) - 570.0 - 160.0 * t.wobble) + 900.0) - 260.0 * falloff(0.3, 0.7, turn)) * 1.5 / t.radius;
  let k = max(0.08 - abs(around - headland), 0.0);
  return max(around, headland) + k * k * 3.0;
}

/// Share of the peak's height.
fn profile(q: vec2f, t: Traits) -> f32 {
  let x = inland(q, t);
  let gentle = smoothstep(0.03, 0.8, x);
  let windward = t.cliffs * smoothstep(-0.1, 0.55, -dot(q, t.lee) / max(length(q), 1.0));
  let cliff = 0.62 * (1.0 - exp(-max(x, 0.0) * 9.0));
  let steeper = 0.5 * (gentle + cliff + sqrt(sq(gentle - cliff) + 0.004)) - 0.03;
  let rim = mix(gentle, steeper, windward);
  return mix(rim, -0.05, t.caldera * smoothstep(0.38, 0.7, x));
}

fn canyonFloor(q: vec2f, t: Traits) -> f32 {
  return mix(-14.0, t.saddle, falloff(0.25, 0.8, abs(dot(q, vec2f(-t.across.y, t.across.x))) / t.radius));
}

/// Metres along the canyon to the nearest of its waterfalls, on this side of it.
fn fallAt(along: f32, side: f32, t: Traits) -> f32 {
  var nearest = 1e4;
  for (var i = 0; i < 4; i++) {
    let h = hash22(vec2i(i, i32(t.peak * 16.0)), 217);
    if ((h.x > 0.5) != (side > 0.0)) { continue; }
    nearest = min(nearest, abs(along - (f32(i) * 0.26 - 0.44 + 0.12 * h.y) * t.radius));
  }
  return nearest;
}

/// The pass: a winding canyon wide enough to fly through, from sea to sea. Also tells how far it is to
/// a waterfall, along the canyon and from the foot of the wall inwards.
fn canyon(q: vec2f, t: Traits) -> vec3f {
  let along = dot(q, vec2f(-t.across.y, t.across.x));
  let c = dot(q, t.across) - t.offset + t.radius * 0.11 * sin(along / t.radius * 3.6 + t.peak);
  let fall = fallAt(along + 9.0 * sin(c / 37.0), c, t);
  // Falling water wears a niche into the wall.
  let niche = exp(-sq(fall / 48.0));
  let outside = abs(c) - 95.0 - 60.0 * t.wobble - 60.0 * niche;
  let wall = max(outside, 0.0);
  // Sheer at the foot, but further up it leans back, or two of them would leave needles between them.
  let rise = mix(2.7, 3.6, niche) * wall * wall / (wall + mix(60.0, 16.0, niche));
  return vec3f(canyonFloor(q, t) + rise - 0.5 * (1.0 - niche) * max(rise - 220.0, 0.0), fall, max(-outside, 0.0));
}

/// Stacks of rock in the shallows, in groups: height with its slope, and distance to the nearest.
fn towers(p: vec2f, share: f32, seed: i32) -> vec4f {
  const SPACING = 420.0;
  let i = vec2i(floor(p / SPACING));
  let ragged = gradientNoise(p / 26.0, seed + 1);
  var best = vec4f(-1e3, 0.0, 0.0, SPACING * 0.6);
  for (var k = 0; k < 9; k++) {
    let cell = i + vec2i(k % 3 - 1, k / 3 - 1);
    let h = hash22(cell, seed);
    if (h.z > share) { continue; }
    let middle = (vec2f(cell) + 0.3 + 0.4 * h.xy) * SPACING;
    for (var j = 0; j < 4; j++) {
      let g = hash22(cell * 4 + vec2i(j, 0), seed + 2);
      // One stands out, the others are what is left of its neighbours.
      let size = select(8.0 + 18.0 * g.w, 24.0 + 34.0 * sq(h.w), j == 0);
      let offset = p - middle - select((g.xy - 0.5) * 190.0, vec2f(0.0), j == 0);
      let d = length(offset);
      best.w = min(best.w, max(d - size * 2.4 - 20.0, 0.0));
      if (d > size * 3.0) { continue; }
      // Leaning: sheer on one side, broken on the other, with a sloping top.
      let lean = vec2f(cos(g.z * 2.0 * PI), sin(g.z * 2.0 * PI));
      let aside = dot(offset, lean) / size;
      let wide = d / size * (1.0 + 0.22 * dot(offset / max(d, 1.0), lean.yx)) + 0.5 * ragged.x;
      let steep = mix(5.5, 2.2, smoothstep(-0.8, 0.8, aside));
      let height = size * (1.5 + 1.6 * h.y - 0.45 * aside + 0.9 * ragged.x - 0.35 * wide * wide - steep * max(wide - 0.62, 0.0));
      // The sea has cut a ledge around the foot.
      let ledge = 1.5 - 9.0 * max(wide - 1.35, 0.0);
      if (max(height, ledge) > best.x) {
        best = vec4f(max(height, ledge), -steep * offset / max(d, 1.0) * step(ledge, height), best.w);
      }
    }
  }
  return best;
}

fn ridgedIsland(p: vec2f, island: Island, texel: f32) -> Ground {
  var t = traitsOf(island);
  let o = p - island.centre;
  let radius = t.radius;

  // Bends the coast into capes and bays, except around the harbour, which has to stay where it is.
  let bay = vec2f(dot(o, t.lee) - radius, dot(o, vec2f(-t.lee.y, t.lee.x)));
  let bent = smoothstep(500.0, 1500.0, length(bay)) * min(radius / 2500.0, 1.0);
  let a = gradientNoise(p / 2300.0, 201);
  let b = gradientNoise(p / 2300.0, 202);
  let c = gradientNoise(p / 610.0, 203);
  let d = gradientNoise(p / 610.0, 204);
  t.wobble = c.x;
  let q = o + bent * (vec2f(a.x, b.x) * 1700.0 + vec2f(c.x, d.x) * 340.0);
  // Transposed Jacobian of that, which turns gradients in q into gradients in p.
  let bend = mat2x2f(
    vec2f(1.0, 0.0) + bent * (a.yz * 0.74 + c.yz * 0.56),
    vec2f(0.0, 1.0) + bent * (b.yz * 0.74 + d.yz * 0.56));

  let x = inland(q, t);
  let stretch = max(length(bend[0]), length(bend[1])) + 0.6;
  let edge = max(-x * radius * 0.67 / stretch - 10.0, 0.0);

  // The sea floor: a shelf that drops away, or a lagoon behind a barrier reef.
  let crossing = gradientNoise(o / 700.0, 208).x;
  var seabed = max(x * 28.0, -9.0) + min(x + 0.24, 0.0) * 420.0;
  let reef = abs(x + 0.33) * radius;
  if (t.reef > 0.0) {
    let lagoon = -12.0 * smoothstep(0.0, 0.16, -x) * falloff(0.24, 0.31, -x) - 1.0;
    seabed = select(-1.0 - max(-x - 0.36, 0.0) * 900.0, lagoon, x > -0.33);
    // Passes let the sea in.
    seabed -= 14.0 * smoothstep(0.22, 0.32, crossing) * falloff(-0.2, -0.1, x);
    // Sand piles up on the reef here and there.
    seabed += (3.6 - max(reef - 25.0, 0.0) * 0.08) * smoothstep(0.12, 0.3, -crossing) * falloff(60.0, 130.0, reef);
  }
  var relief = Relief(max(seabed, SEA_FLOOR), vec2f(0.0));
  var cut = 0.5;
  var stream = 0.0;
  var mist = 0.0;
  // Lower along crests and edges, where gullies from both sides would leave a row of teeth.
  var even = 1.0;
  var shore = edge;
  if (t.reef > 0.0 ) { shore = min(shore, max(reef - 130.0, 0.0) * 0.65 / stretch); }

  if (x > 0.0) {
    let e = 6.0;
    let gorge = canyon(q, t);
    let wall = gorge.x;
    // The rim of a crater sinks towards the pass, or it would end in a horn.
    let own = profile(q, t);
    let share = own * (1.0 - 0.5 * t.caldera * falloff(60.0, 500.0, wall));
    let shareSlope = vec2f(profile(q + vec2f(e, 0.0), t), profile(q + vec2f(0.0, e), t)) - own;
    let n = gradientNoise(q / 1250.0 + island.seed.zw * 50.0, 211);
    let blunt = sqrt(n.x * n.x + 0.002);
    let ridge = 1.0 - blunt * 1.9;
    let crest = 0.5 + 0.62 * ridge * ridge;
    let crestSlope = -1.24 * ridge * 1.9 * n.x / blunt * n.yz / 1250.0;
    // A beach rises quickly to the land behind it.
    let berm = 3.0 * (1.0 - exp(-x * radius / 20.0));
    relief = Relief(berm + x * 45.0 + t.peak * share * crest,
      bend * (t.peak * (shareSlope / e * crest + share * crestSlope) - 45.0 / radius * q / max(length(q), 1.0)));

    // The great valleys, which stop short of the coastal plain.
    // They run outwards, or they would close around the summits.
    let outwards = bend * (-t.peak / radius * 1.3 * q / max(length(q), 200.0));
    let valleys = cutGullies(relief, mix(relief.slope, outwards, 0.6), p, clamp(radius * 0.4, 520.0, 900.0), 0.8 * smoothstep(20.0, 260.0, relief.height), 212);
    cut = valleys.cut;
    relief = valleys.relief;
    even = smoothstep(0.02, 0.2, abs(n.x)) * smoothstep(0.1, 0.4, valleys.cut) *
      mix(1.0, smoothstep(0.02, 0.14, abs(x - 0.42)), t.caldera);

    const REACH = 800.0;
    if (wall < relief.height + REACH) {
      let east = canyon(q + vec2f(e, 0.0), t);
      let south = canyon(q + vec2f(0.0, e), t);
      let side = bend * (vec2f(east.x, south.x) - wall) / e;
      // Waterfalls come out of a valley that hangs high above the canyon.
      let aside = gorge.y / 150.0;
      let asideSlope = bend * (vec2f(east.y, south.y) - gorge.y) / e / 150.0;
      let behind = clamp((wall - relief.height) / REACH, 0.0, 1.0);
      let behindSlope = 6.0 * behind * (1.0 - behind) * (side - relief.slope) / REACH;
      let near = falloff(0.0, 1.0, behind);
      let valley = 0.45 * exp(-aside * aside);
      relief.slope += valley * (relief.height * (2.0 * aside * near * asideSlope + behindSlope) - near * relief.slope);
      relief.height *= 1.0 - valley * near;
      even *= smoothstep(10.0, 90.0, abs(relief.height - wall));
      // The river has cut a lip into the edge.
      relief.height -= 12.0 * exp(-sq(gorge.y / 20.0)) * falloff(0.0, 160.0, wall - relief.height);
      // Water: wide enough to see from afar, and a pool below.
      let foot = wall - max(canyonFloor(q, t), 0.0);
      let width = mix(7.0, 24.0, falloff(0.0, 8.0, foot));
      stream = falloff(0.0, 2.0, gorge.y / max(width, 0.8 * texel)) * falloff(60.0, 170.0, wall - relief.height) * smoothstep(60.0, 110.0, relief.height);
      if (wall < relief.height) {
        cut = 0.7;
        // Spray hangs where the falls hit the ground.
        mist = exp(-sq(gorge.y / 55.0) - gorge.z / 35.0) * falloff(0.0, 70.0, foot) * smoothstep(60.0, 140.0, relief.height);
      }
      // Nothing else wears the rock behind the water.
      even *= smoothstep(12.0, 40.0, gorge.y);
      let carved = higher(Relief(-relief.height, -relief.slope), Relief(-wall, -side), 60.0);
      relief = Relief(-carved.height, -carved.slope);
    }
  }
  if (abs(x + 0.09) < 0.2) {
    let tower = towers(p, t.towers + 0.15, 215);
    // They sink where they would be in the way.
    let sunk = 6.0 + 400.0 * smoothstep(0.02, 0.06, abs(x + 0.08) - 0.08) + 300.0 * falloff(-0.6, -0.1, -dot(o, t.lee) / max(length(o), 1.0));
    relief = higher(relief, Relief(tower.x - sunk, tower.yz), 4.0);
    shore = min(shore, tower.w);
  } else { shore = min(shore, max(abs(x + 0.09) - 0.17, 0.0) * radius * 0.67 / stretch); }

  if (relief.height > 0.0) {
    // Summits and walls crumble.
    let crumbled = gradientNoise(p / 150.0, 209);
    let loss = 70.0 * smoothstep(0.7, 1.6, length(relief.slope)) * smoothstep(90.0, 300.0, relief.height);
    let broken = gradientNoise(p / 52.0, 210);
    relief.height -= loss * (0.75 + crumbled.x + 0.5 * broken.x);
    relief.slope -= loss * (crumbled.yz / 150.0 + broken.yz / 104.0);
    var width = 270.0;
    var fall = relief.slope;
    for (var i = 0; i < 5; i++) {
      if (width < 3.0 * texel) { break; }
      if (i == 2) {
        // Beds of lava, some harder than others, weather into ledges.
        let layer = relief.height / 46.0 + 1.2 * a.x + 0.5 * c.x + dot(o, island.seed.xy - 0.5) / 700.0;
        let bed = layer + 0.4 * sin(1.7 * layer);
        let within = fract(bed);
        // Thick and thin, and cut through by the larger gullies.
        let hard = (0.15 + 0.6 * hash22(vec2i(i32(floor(bed)), 0), 216).x) * falloff(0.45, 0.8, cut) * smoothstep(0.5, 1.2, length(relief.slope)) * smoothstep(10.0, 40.0, relief.height);
        relief.height -= 46.0 * hard * (within - within * within * within);
        relief.slope *= 1.0 - hard * (1.0 - 3.0 * within * within);
      }
      let fine = cutGullies(relief, fall, p, width, (0.52 - 0.07 * f32(i)) * smoothstep(3.0, 6.0 + width, relief.height) * smoothstep(3.0, 6.0, width / texel) * even, 220 + i);
      cut = mix(cut, fine.cut, 0.35);
      even = min(even, 0.3 + 0.7 * smoothstep(0.1, 0.5, fine.cut));
      relief = fine.relief;
      fall = fine.fall;
      width *= 0.47;
    }
  }

  // The harbour: shallow water, a beach, and a plain that rises gently to the foot of the hills.
  let plain = length(max(abs(bay + vec2f(240.0, 0.0)) - vec2f(300.0, 280.0), vec2f(0.0)));
  let settled = falloff(0.0, 210.0, min(plain, 0.7 * max(length(bay - vec2f(90.0, 0.0)) - 430.0, 0.0)));
  let off = bay.x - 0.0006 * bay.y * bay.y;
  let ground = select(-0.016 * min(off, 330.0) - 0.01 * max(off - 330.0, 0.0), 0.075 * min(-off, 40.0) + 0.013 * max(-off - 40.0, 0.0), off < 0.0);
  relief.height = mix(relief.height, ground, settled);
  if (settled > 0.0) { shore = min(shore, max(off * 0.8 - 10.0, 0.0)); }
  return Ground(relief.height, shore, vec4f(stream * (1.0 - settled), 0.0, 0.5 - 0.5 * mist, mix(max(cut, 0.1), 0.0, settled)));
}

fn volcanicIsland(p: vec2f, island: Island, texel: f32) -> Ground {
  let o = p - island.centre;
  let r = length(o);
  let radius = island.radius;
  let rim = craterRim(radius);
  let lava = lavaDistance(o, island.harbour, radius);
  let flow = lava.x;
  let width = lavaWidth(r, radius);
  // Lava keeps to its path and reaches the sea at `radius` (see `plume` in volcano.wgsl), between capes and coves.
  let coast = (gradientNoise(p / 700.0, 205).x * 0.13 + gradientNoise(p / 260.0, 206).x * 0.05) * smoothstep(1.0, 7.0, flow / width);
  let x = 1.0 - r / radius + coast * smoothstep(0.6, 1.0, r / radius);
  let k = 1.0 - CRATER_RADIUS / radius;
  var relief = Relief(coneHeight(radius * (1.0 - x), radius), -rim / radius * (1.6 * abs(x) + 0.2) / (0.8 * k * k + 0.2 * k) * o / max(r, 1.0));
  if (x < 0.0) { relief.height = max(x * 180.0, -7.0) + min(x + 0.12, 0.0) * 700.0; }
  var cut = 0.5;
  if (x > 0.0 && r > CRATER_RADIUS) {
    var spacing = 230.0;
    var fall = relief.slope;
    let calm = smoothstep(CRATER_RADIUS, 2.5 * CRATER_RADIUS, r) * smoothstep(0.0, 0.1, x) * smoothstep(1.0, 3.0, flow / width);
    for (var i = 0; i < 4; i++) {
      if (spacing < 3.0 * texel) { break; }
      let fine = cutGullies(relief, fall, p, spacing, 0.26 * calm, 230 + i);
      cut = mix(cut, fine.cut, 0.4);
      relief = fine.relief;
      fall = fine.fall;
      spacing *= 0.45;
    }
  }
  // Flows build up banks on both sides, and new land where they end.
  let bank = flow / width;
  relief.height += (5.0 * exp(-sq((bank - 1.2) * 2.5)) + 2.5 * falloff(0.9, 1.1, bank)) * smoothstep(-0.02, 0.02, x);
  // Crust that has piled up between the strands.
  relief.height += 5.0 * smoothstep(0.0, 9.0, lava.y) * falloff(0.8, 1.1, bank) * smoothstep(0.0, 0.02, x);
  // How much the ground around glows.
  var heat = exp(-max(lava.y, 0.0) / 45.0) * smoothstep(-0.004, 0.006, x);
  if (r < CRATER_RADIUS) {
    // Flows leave through notches in the rim.
    let notch = 26.0 * falloff(1.0, 2.6, bank);
    let inside = CRATER_RADIUS - r;
    relief.height = min(rim - notch, rim) - CRATER_DEPTH * smoothstep(0.0, CRATER_RADIUS - LAVA_LAKE_RADIUS, inside + coast * 300.0);
    heat = max(heat, exp(-max(r - LAVA_LAKE_RADIUS, 0.0) / 60.0));
    cut = 0.5;
  } else {
    relief.height -= 26.0 * falloff(1.0, 2.6, bank) * falloff(0.0, 160.0, r - CRATER_RADIUS);
  }
  let bare = smoothstep(0.05, 0.35, x + coast * 3.0);
  return Ground(relief.height, max(r - 1.13 * radius, 0.0), vec4f(0.0, heat, 0.51 + 0.49 * bare, cut));
}

fn atoll(p: vec2f, island: Island) -> Ground {
  let radius = island.radius;
  let o = p - island.centre;
  let bent = min(radius / 2500.0, 1.0);
  let q = o + bent * (vec2f(gradientNoise(p / 2300.0, 201).x, gradientNoise(p / 2300.0, 202).x) * 1700.0 +
    vec2f(gradientNoise(p / 610.0, 203).x, gradientNoise(p / 610.0, 204).x) * 330.0);
  // Metres outwards from the middle of the reef.
  let out = length(q) - radius * 0.86;
  let along = gradientNoise(o / 820.0, 205).x;
  let gaps = gradientNoise(o / 260.0, 206).x;
  // Coral grows up to the surface where the swell brings food, and sand drifts inwards from it.
  var height = select(
    -0.7 - smoothstep(60.0, 900.0, -out - 90.0) * 21.0 - max(-out - 90.0, 0.0) * 0.012,
    -0.8 - max(out - 110.0, 0.0) * 0.55, out > 0.0);
  // Heads of coral rise from the floor of the lagoon.
  height += (-1.5 - height) * smoothstep(0.42, 0.6, gradientNoise(o / 140.0, 207).x + 0.12) * falloff(-120.0, -40.0, out);
  let motu = smoothstep(-0.12, 0.12, along + 0.35 * gaps + 0.12);
  height += (5.6 + 2.0 * gaps) * motu * falloff(30.0, 85.0 + 45.0 * along, abs(out + 25.0));
  height -= 17.0 * smoothstep(0.3, 0.4, -along) * falloff(140.0, 420.0, abs(out));
  return Ground(max(height, SEA_FLOOR), max(abs(out + 25.0) - 150.0, 0.0) * 0.4, vec4f(0.0, 0.0, 0.5, 0.4));
}

/// Limestone towers that rise out of a shallow lagoon, some of them joined into rings around pools.
fn karst(p: vec2f, island: Island) -> Ground {
  const SPACING = 300.0;
  let radius = island.radius;
  let turn = mat2x2f(cos(island.harbour), sin(island.harbour), -sin(island.harbour), cos(island.harbour));
  let bent = vec2f(gradientNoise(p / 900.0, 240).x, gradientNoise(p / 900.0, 241).x) * 420.0;
  let q = turn * (p - island.centre) + bent;
  let coarse = gradientNoise(p / 130.0, 242).x;
  let rough = gradientNoise(p / 47.0, 243).x;
  let edge = 17.0 * coarse + 15.0 * rough + 6.0 * gradientNoise(p / 17.0, 244).x;
  let outside = length(q) / radius - 1.0;
  var height = -4.5 - 7.0 * gradientNoise(p / 420.0, 245).x - 330.0 * sq(max(outside + 0.12, 0.0)) - 110.0 * max(outside, 0.0);
  // No tower is nearer than this that is not among the cells around.
  var shore = max(130.0, 0.7 * (length(q) - radius - 330.0));
  let home = vec2i(floor(q / SPACING));
  // Nothing stands in the way through the arches.
  var way = 1e4;
  for (var i = 0; i < ARCHES; i++) {
    let arch = archOf(island, i);
    let o = p - arch.xy;
    let s = vec2f(dot(o, vec2f(-arch.w, arch.z)), dot(o, arch.zw));
    way = min(way, length(vec2f(s.x, max(abs(s.y) - 420.0, 0.0))));
    let shape = archShape(i);
    // A fin or a ridge, whose ends lean and whose crest is higher than the roof.
    let half = vec2f(shape.x + mix(92.0, 130.0, f32(i)), shape.z * 0.62);
    let beside = abs(s) - half + 34.0;
    // The pillars are stouter than the span between them.
    let pillar = smoothstep(0.7, 1.4, abs(s.x) / shape.x);
    let within = 34.0 - length(max(beside, vec2f(0.0))) - min(max(beside.x, beside.y), 0.0) + mix(0.25, 0.75, pillar) * edge - 4.0 + 8.0 * pillar;
    shore = min(shore, max(0.7 * (-within - 20.0), 0.0));
    let aside = s.x / half.x;
    let crest = shape.y * (1.4 + 0.75 * smoothstep(-0.2, 0.75, aside) - 0.95 * smoothstep(0.7, 1.0, aside) - 0.7 * smoothstep(0.5, 1.0, -aside) + (0.25 + 0.9 * pillar) * coarse) + 14.0 * rough;
    let wall = 7.0 * (1.0 + 0.5 * rough) * within;
    let t = clamp(0.5 + (crest - wall) / 24.0, 0.0, 1.0);
    height = max(height, select(-1.0 - 5.0 * exp(within / 7.0) + 0.16 * within, mix(crest, wall, t) - 12.0 * t * (1.0 - t) - 6.0, within > 0.0));
  }
  for (var k = 0; k < 9; k++) {
    let cell = home + vec2i(k % 3 - 1, k / 3 - 1);
    let h = hash22(cell, i32(island.seed.x * 1e4));
    let g = hash22(cell, i32(island.seed.y * 1e4));
    let middle = (vec2f(cell) + 0.5 + 0.34 * (h.xy - 0.5)) * SPACING;
    let far = length(middle) / radius;
    // They come in groups, with open water between.
    if (far > 1.0 || h.z < 0.45 * far * far - 0.6 * gradientNoise(middle / 800.0, 246).x) { continue; }
    let v = q - middle;
    // Most follow the folds of the rock.
    let along = vec2f(sin(2.0 * h.w - 1.0), cos(2.0 * h.w - 1.0));
    let s = vec2f(dot(v, along), dot(v, vec2f(-along.y, along.x)));
    // The middle of the field has the largest.
    var size = mix(30.0, 84.0, g.x * g.x) * (1.2 - 0.5 * far);
    var tall = min(30.0 + size * mix(1.3, 3.2, g.y), 260.0);
    // Metres from the foot inwards.
    var within: f32;
    if (g.w < 0.14) {
      let around = s / max(length(v), 1.0);
      size = 36.0 + 14.0 * around.x;
      tall = 80.0 + 70.0 * g.y + 80.0 * around.y * around.x;
      within = size - abs(length(v) - 122.0);
    } else {
      let shape = vec2f(mix(1.0, 2.8, g.z * g.z), 1.0);
      let r = length(s / shape);
      within = (size - r) * r / max(length(s / (shape * shape)), 0.5);
    }
    within += edge - 1.5 * max(150.0 - way, 0.0);
    shore = min(shore, max(0.7 * (-within - 50.0), 0.0));
    // Some have a beach out of the swell.
    let sheltered = smoothstep(0.2, 0.7, s.x / max(length(v), 1.0)) * step(0.45, h.w);
    if (within > 0.0) {
      // Sheer walls, broken by a ledge, below a rounded top.
      let steep = mix(5.0, 10.0, h.w) * (1.0 + 0.9 * rough);
      let ledge = tall * (0.3 + 0.4 * h.w);
      let climb = steep * within - 7.0 * (1.0 - sheltered);
      let wall = min(climb, max(ledge, climb - steep * 22.0 * max(coarse + rough + 0.1, 0.0)));
      // Broken up into several heads.
      let dome = tall * (1.0 - 0.45 * sq(max(1.0 - within / size, 0.0)) + 0.75 * coarse + 0.3 * rough);
      let t = clamp(0.5 + (dome - wall) / 24.0, 0.0, 1.0);
      height = max(height, mix(dome, wall, t) - 12.0 * t * (1.0 - t));
    } else {
      // A shelf of coral, washed out along the rock.
      height = max(height, mix(-1.1 - 6.0 * exp(within / 7.0), 2.9, sheltered) + within * mix(0.16, 0.085, sheltered));
    }
  }
  return Ground(max(height, SEA_FLOOR), shore, vec4f(1.0, 1.0, 0.5, 0.45 + 0.4 * coarse));
}

fn archipelago(p: vec2f, texel: f32) -> Ground {
  var found = Ground(SEA_FLOOR, 6000.0, vec4f(0.0));
  let home = vec2i(floor(p / ISLAND_SPACING));
  for (var i = 0; i < 9; i++) {
    let island = islandIn(home + vec2i(i % 3 - 1, i / 3 - 1));
    if (island.radius == 0.0) { continue; }
    let r = length(p - island.centre);
    if (r > island.radius * 2.6) {
      found.shore = min(found.shore, r - island.radius * 2.1);
      continue;
    }
    var ground: Ground;
    switch island.kind {
      case ATOLL: { ground = atoll(p, island); }
      case VOLCANO: { ground = volcanicIsland(p, island, texel); }
      case KARST: { ground = karst(p, island); }
      default: { ground = ridgedIsland(p, island, texel); }
    }
    let shore = min(found.shore, ground.shore);
    if (ground.height > found.height) { found = ground; }
    found.shore = shore;
  }
  // Waves have smoothed the bottom where they break.
  let rough = mix(0.2, 1.0, smoothstep(3.0, 9.0, abs(found.height + 1.5)));
  if (found.height > SEA_FLOOR) {
    found.height += (gradientNoise(p / 90.0, 206).x * 2.2 + gradientNoise(p / 31.0, 207).x * 0.8) * rough;
  }
  return found;
}

@compute @workgroup_size(8, 8)
fn generateTerrain(@builtin(global_invocation_id) id: vec3u) {
  let surveying = bricks[0].level == SURVEY;
  let point = id.x * 8u + id.y;
  let brick = bricks[select(id.x / RAW_SIZE, point, surveying)];
  let at = vec2u(id.x % RAW_SIZE, id.y);
  let texel = brick.coord * i32(TERRAIN_BRICK) + vec2i(at) - i32(RIM);
  let size = select(TERRAIN_TEXEL * f32(1u << brick.level), 8.0, surveying);
  let ground = archipelago(select((vec2f(texel) + 0.5) * size, bitcast<vec2f>(brick.coord), surveying), size);
  if (surveying) {
    raw[point] = bitcast<u32>(ground.height);
    return;
  }
  raw[(id.x / RAW_SIZE * RAW_SIZE + at.y) * RAW_SIZE + at.x] =
    u32(clamp((ground.height + 100.0) * 32.0, 0.0, 65535.0)) | (u32(clamp(ground.shore, 0.0, 32767.0)) << 16u) |
    (u32(ground.cover.r * ground.cover.g) << 31u);
  if (all(at - RIM < vec2u(TERRAIN_BRICK))) {
    textureStore(coverOut, texel & vec2i(1023), brick.level, ground.cover);
  }
}

/// Texels count from the corner of the brick.
fn rawAt(brick: u32, texel: vec2i) -> u32 {
  let at = vec2u(texel + i32(RIM));
  return raw[(brick * RAW_SIZE + at.y) * RAW_SIZE + at.x];
}

/// Metres to the nearest land, at least.
fn shoreAt(brick: u32, texel: vec2i) -> f32 { return f32((rawAt(brick, texel) >> 16u) & 0x7fffu); }

fn heightAt(texel: vec2i) -> f32 { return textureLoad(wider, texel & vec2i(1023), 0, 0).r; }

// The surroundings of a workgroup, in texels of the wider level: heights close by, and further out the highest point of each block.
const BLOCK = 4;
const BLOCKS = 21;
const CLOSE = 5 * BLOCK;
var<workgroup> closeHeights: array<f32, CLOSE * CLOSE>;
var<workgroup> peaks: array<f32, BLOCKS * BLOCKS>;

const BELL = array(0.0625, 0.25, 0.375, 0.25, 0.0625);

/// Adds how far rays may go from each point, by looking around for what rises steepest from there.
@compute @workgroup_size(8, 8)
fn measureTerrain(@builtin(global_invocation_id) id: vec3u) {
  let local = id.xy % 8u;
  let index = local.x + 8u * local.y;
  let brick = id.x / TERRAIN_BRICK;
  let level = bricks[brick].level;
  let own = vec2i(vec2u(id.x % TERRAIN_BRICK, id.y));
  let texel = bricks[brick].coord * i32(TERRAIN_BRICK) + own;
  // Blocks lie around this.
  let middle = (texel - vec2i(local) + 4) / 4;
  let outlook = TERRAIN_OUTLOOK * f32(1u << level);
  let shore = shoreAt(brick, own);
  // Out at sea there is nothing to look for.
  let busy = shoreAt(brick, own - vec2i(local)) < outlook + 12.0 * TERRAIN_TEXEL * f32(1u << level);
  if (busy) {
    for (var i = i32(index); i < CLOSE * CLOSE; i += 64) {
      let at = middle + vec2i(i % CLOSE, i / CLOSE) - CLOSE / 2;
      let height = heightAt(at);
      // Where it bulges there may be a crest between the texels, and smoothing has lowered it.
      let bulge = 2.0 * height - vec2f(
        heightAt(at - vec2i(1, 0)) + heightAt(at + vec2i(1, 0)),
        heightAt(at - vec2i(0, 1)) + heightAt(at + vec2i(0, 1)));
      closeHeights[i] = height + 1.7 * max(max(bulge.x, bulge.y), 0.0);
    }
    for (var i = i32(index); i < BLOCKS * BLOCKS; i += 64) {
      let start = middle + vec2i(i % BLOCKS, i / BLOCKS) * BLOCK - BLOCKS * BLOCK / 2;
      var lowest = 1e4;
      var highest = 0.0;
      for (var j = 0; j < BLOCK * BLOCK; j++) {
        let height = heightAt(start + vec2i(j % BLOCK, j / BLOCK));
        lowest = min(lowest, height);
        highest = max(highest, height);
      }
      peaks[i] = mix(lowest, highest, 1.5);
    }
  }
  workgroupBarrier();

  // Knife crests that run across the grid would come out as saws, so heights are smoothed a little.
  var height = 0.0;
  var slope = vec2f(0.0);
  for (var i = 0; i < 25; i++) {
    let offset = vec2i(i % 5 - 2, i / 5 - 2);
    let near = f32(rawAt(brick, own + offset) & 0xffffu) / 32.0 - 100.0;
    let weight = BELL[i % 5] * BELL[i / 5];
    height += near * weight;
    // The derivative of the bell.
    slope += near * weight * vec2f(offset);
  }
  slope /= TERRAIN_TEXEL * f32(1u << level);
  // Towers are so slim that this would wear them down, and that wider levels do not show them.
  let slim = level > 2u && rawAt(brick, own) >> 31u == 1u;
  if (slim) { height = f32(rawAt(brick, own) & 0xffffu) / 32.0 - 100.0; }

  var reach = shore;
  if (slim && shore < outlook) {
    reach = -0.25;
  } else if (level >= TERRAIN_LEVELS - 2u && shore < 0.05 * outlook) {
    // Nothing is wider, but no slope is steeper than this so far away. Rays that come in low over the sea
    // would run out of steps if this began any further from the shore.
    reach = -0.6;
  } else if (busy && level < TERRAIN_LEVELS - 2u && shore < outlook) {
    let ground = max(height, 0.0);
    let size = 4.0 * TERRAIN_TEXEL * f32(1u << level);
    let at = (vec2f(texel) + 0.5) / 4.0 - vec2f(middle);
    var gentlest = 30.0;
    for (var i = 0; i < CLOSE * CLOSE; i++) {
      let d = length(vec2f(vec2i(i % CLOSE, i / CLOSE) - CLOSE / 2) + 0.5 - at);
      gentlest = min(gentlest, max(d - 0.4, 0.6) * size / max(closeHeights[i] - ground, 0.1));
    }
    for (var i = 0; i < BLOCKS * BLOCKS; i++) {
      let block = vec2i(i % BLOCKS, i / BLOCKS) - BLOCKS / 2;
      if (max(abs(block.x), abs(block.y)) <= CLOSE / BLOCK / 2) { continue; }
      let d = length(max(abs(vec2f(block * BLOCK) - at) - 0.5 * f32(BLOCK), vec2f(0.0)));
      gentlest = min(gentlest, d * size / max(peaks[i] - ground, 0.1));
    }
    reach = -0.9 * gentlest;
  }
  atomicMax(&summits[summitAt(texel >> vec2u(SUMMIT_BLOCK), level)], u32(max(height - SEA_FLOOR, 0.0) * 10.0) + 1u);
  textureStore(fieldOut, texel & vec2i(1023), 0, vec4f(height, reach, slope));
}
