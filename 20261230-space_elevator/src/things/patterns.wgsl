// Patterns that materials are made of, computed from a place in metres. Each fades to its average before it gets finer
// than the pixels.

fn noise2(p: vec2f, layer: f32) -> f32 { return noise3(vec3f(p, layer)); }

struct Grain { colour: f32, pore: f32 }

/// Lines of growth and fine pores of a board.
fn grain(uv: vec2f, tone: f32, pixel: f32) -> Grain {
  let warp = noise2(uv * vec2f(1.1, 6.0), tone * 91.0) * 2.2 + noise2(uv * vec2f(0.35, 2.0), tone * 37.0) * 3.0;
  let rings = 0.5 + 0.5 * sin(uv.y * 90.0 + warp * 4.5);
  let fibre = noise2(uv * vec2f(9.0, 420.0), tone * 13.0);
  return Grain(mix(0.5, rings * 0.42 + noise2(uv * vec2f(1.3, 34.0), tone * 7.0) * 0.58, resolved(0.06, pixel)),
    mix(0.5, fibre, resolved(0.004, pixel)));
}

struct Tiled { tone: f32, joint: f32 }

/// Boards or slabs of a size, each row shifted against the next, and how much of a joint there is.
fn tiled(uv: vec2f, size: vec2f, joint: f32, pixel: f32) -> Tiled {
  let row = floor(uv.y / size.y);
  let u = uv.x / size.x + hash21(vec2f(row, 7.0));
  let id = vec2f(floor(u), row);
  let d = (0.5 - abs(vec2f(fract(u), fract(uv.y / size.y)) - 0.5)) * size;
  let near = min(d.x, d.y);
  let line = saturate((joint * 0.5 - near) / max(pixel, 1e-4) + 0.5) * saturate(joint / max(pixel, 1e-4));
  return Tiled(mix(0.5, hash21(id + 3.0), resolved(size.y * 2.0, pixel)), line);
}

/// A flower on a thread above a blue Earth, with a sun and three people, in crayon.
fn childsDrawing(uv: vec2f) -> vec3f {
  // u grows to the right and v downwards; hands are not steady, and wax skips the valleys of the paper.
  let shake = vec2f(noise2(uv * 9.0, 1.0), noise2(uv * 9.0, 2.0)) - 0.5;
  let p = vec2f(uv.x * 1.42, 1.0 - uv.y) + shake * 0.045;
  let wax = smoothstep(0.30, 0.62, noise2(uv * vec2f(170.0, 120.0), 5.0) + 0.25 * noise2(uv * 40.0, 6.0));
  var c = vec3f(0.74, 0.70, 0.62);
  let stroke = 0.5 + 0.5 * sin((p.x * 0.8 + p.y) * 150.0 + 6.0 * noise2(uv * 5.0, 3.0));
  let below = length(p - vec2f(0.70, -0.95)) - 1.18;
  c = mix(c, vec3f(0.06, 0.16, 0.50), smoothstep(0.02, -0.01, below) * wax * (0.45 + 0.55 * stroke));
  c = mix(c, vec3f(0.10, 0.34, 0.12), smoothstep(0.01, -0.01, length((p - vec2f(0.55, 0.10)) * vec2f(1.0, 1.7)) - 0.09) * wax);
  let thread = abs(p.x - 0.71);
  c = mix(c, vec3f(0.10, 0.09, 0.10), smoothstep(0.009, 0.003, thread) * step(0.2, p.y) * wax);
  // Petals, each in a colour of its own.
  let q = p - vec2f(0.71, 0.56);
  let turn = atan2(q.y, q.x) / (2.0 * PI) * 8.0;
  let k = floor(turn + 0.5);
  let a = (turn - k) / 8.0 * 2.0 * PI;
  let r = length(q);
  let leaf = abs(a) * r - 0.055 * sin(PI * saturate((r - 0.05) / 0.27));
  let colour = 0.5 + 0.5 * cos(vec3f(0.0, 2.1, 4.2) + k * 2.4);
  let inside = smoothstep(0.004, -0.004, leaf) * step(0.05, r) * step(r, 0.32);
  c = mix(c, mix(vec3f(0.55, 0.10, 0.22), colour * vec3f(0.65, 0.42, 0.65), 0.65), inside * wax * (0.55 + 0.45 * stroke));
  c = mix(c, vec3f(0.12, 0.08, 0.10), smoothstep(0.007, 0.002, abs(leaf)) * step(0.05, r) * step(r, 0.32) * wax);
  // The cabin, and who is in it.
  let hut = length((p - vec2f(0.71, 0.47)) * vec2f(0.85, 1.5)) - 0.065;
  c = mix(c, vec3f(0.78, 0.50, 0.10), smoothstep(0.004, -0.004, hut) * wax);
  for (var i = 0; i < 3; i++) {
    let o = p - vec2f(0.675 + 0.035 * f32(i), 0.468);
    let tall = select(0.030, 0.020, i == 1);
    let figure = min(length(o - vec2f(0.0, tall)) - 0.0085, max(abs(o.x) - 0.003, abs(o.y - tall * 0.3) - tall * 0.6));
    c = mix(c, vec3f(0.10, 0.07, 0.07), smoothstep(0.003, -0.001, figure));
  }
  let s = p - vec2f(1.20, 0.80);
  let ray = smoothstep(0.5, 0.75, abs(fract(atan2(s.y, s.x) / PI * 6.0) - 0.5) * 2.0) * step(0.10, length(s)) * step(length(s), 0.175);
  c = mix(c, vec3f(0.80, 0.52, 0.05), max(smoothstep(0.085, 0.078, length(s)), ray) * wax);
  return c;
}

const ROOM = vec3f(3.2, 2.9, 4.2);
/// Half the size of a window in it.
const PANE = vec2f(1.18, 0.86);

/// Distance to the edge of the window of a room, below zero inside.
fn paneEdge(uv: vec2f) -> f32 {
  let q = abs((fract(uv / ROOM.xy) - 0.5) * ROOM.xy) - PANE + 0.24;
  return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0) - 0.24;
}

/// Light from a row of rooms behind windows: `inward` is the way of the ray along u, along v, and into the wall.
fn roomBehind(uv: vec2f, inward: vec3f, seed: f32, pixel: f32) -> vec3f {
  let cell = floor(uv / ROOM.xy);
  let entry = vec3f(uv - cell * ROOM.xy, 0.0);
  let d = vec3f(inward.xy, max(inward.z, 0.05));
  let ends = select(vec3f(0.0), ROOM, d > vec3f(0.0));
  let t = (ends - entry) / select(d, vec3f(1e-4), abs(d) < vec3f(1e-4));
  let far = min(t.x, min(t.y, t.z));
  let q = (entry + d * far) / ROOM;
  let kind = hash21(cell + vec2f(seed * 7.0, 11.0));
  let other = hash21(cell + vec2f(3.0, seed * 5.0));
  let third = hash21(cell + vec2f(seed * 3.0, 29.0));
  // A lamp on one side, a strip of light above, wood below.
  let pool = 0.30 + 1.1 * exp(-3.0 * length(q - vec3f(0.15 + 0.7 * other, 0.55, 0.8)));
  var wall = mix(vec3f(0.95, 0.88, 0.76), vec3f(0.80, 0.52, 0.30), step(0.55, third)) * pool;
  if (far == t.y) { wall = select(vec3f(0.36, 0.24, 0.14) * pool, vec3f(0.72, 0.68, 0.62) * 0.55 + 4.0 * smoothstep(0.07, 0.04, abs(q.z - 0.5)) * step(0.4, other), d.y > 0.0); }
  if (far == t.z) {
    // Shelves with books, or leaves, as shades against the light.
    let shelf = step(0.62, third) * step(0.30, q.y) * smoothstep(0.10, 0.06, abs(fract(q.y * 5.0) - 0.30)) * step(hash21(vec2f(floor(q.x * 26.0), floor(q.y * 5.0) + cell.x)), 0.7);
    wall *= 1.0 - 0.75 * shelf;
  }
  // Plants and backs of chairs close to the glass.
  let near = entry.xy + d.xy / d.z * 0.7;
  let leaves = noise3(vec3f(near * 5.0, cell.x + seed * 17.0)) * 0.7 + noise3(vec3f(near * 13.0, cell.x)) * 0.3;
  let plant = step(third, 0.36) * smoothstep(0.03, -0.03, near.y - 0.35 - 1.9 * leaves * exp(-sq((near.x - 0.8 - 1.5 * other) / 0.55)));
  wall *= 1.0 - 0.93 * plant;
  // A blind of paper, drawn down some way.
  let drawn = smoothstep(-0.02, 0.02, entry.y - ROOM.y * mix(1.0, 0.35, smoothstep(0.72, 1.0, other)));
  wall = mix(wall, vec3f(0.62, 0.50, 0.36), drawn);
  // Asleep, awake, and all in between.
  let level = select(0.35 + 1.15 * sq(third), 0.030, kind < 0.34);
  let tint = mix(vec3f(1.0), vec3f(1.0, 1.45, 2.3), 0.55 * step(0.8, kind));
  return mix(vec3f(0.36, 0.33, 0.29), wall, resolved(3.0, pixel)) * mix(0.62, level, resolved(5.0, pixel)) * tint;
}

/// Cladding of ceramic: large plates, some of them of smaller ones, with a row of fasteners along their edges.
fn cladding(uv: vec2f, pixel: f32) -> Tiled {
  let plate = tiled(uv, vec2f(4.5, 1.25), 0.016, pixel);
  let small = tiled(uv + 3.1, vec2f(1.125, 0.625), 0.008, pixel);
  let divided = step(0.62, plate.tone) * resolved(2.0, pixel);
  let dots = length((fract(uv / vec2f(0.375, 0.3125) + 0.5) - 0.5) * vec2f(0.375, 0.3125));
  let fastener = smoothstep(0.016, 0.010, dots) * resolved(0.05, pixel) * 0.5;
  return Tiled(mix(plate.tone, small.tone, 0.6 * divided), saturate(max(plate.joint, small.joint * divided * 0.7) + fastener));
}

/// The skin of the station: fields of tiles in whites that do not quite match, some of them replaced later; here and
/// there a hatch, its outline and a stripe of colour. Returns the colour, and how rough it is.
fn hull(uv: vec2f, pixel: f32) -> vec4f {
  let area = tiled(uv + 1.7, vec2f(9.0, 2.5), 0.05, pixel);
  let plate = cladding(uv, pixel);
  let cool = hash21(vec2f(area.tone * 91.0, 2.0));
  let white = mix(vec3f(0.50, 0.46, 0.39), vec3f(0.39, 0.41, 0.43), cool * resolved(3.0, pixel) + 0.5 * (1.0 - resolved(3.0, pixel)));
  // Sun and dust, streaked along the seams.
  let worn = noise2(uv * vec2f(0.35, 1.6), 5.0) * 0.55 + noise2(uv * 0.23, 6.0) * 0.45;
  var colour = white * (0.66 + 0.50 * area.tone) * (0.86 + 0.28 * plate.tone) * (0.68 + 0.52 * worn);
  // A tile that is newer than its neighbours, or that had to be patched in dark felt.
  let odd = step(0.955, plate.tone) * resolved(1.5, pixel);
  colour = mix(colour, select(vec3f(0.68), vec3f(0.13, 0.13, 0.14), fract(plate.tone * 311.0) > 0.6), odd);
  colour *= (1.0 - 0.75 * plate.joint) * (1.0 - 0.85 * area.joint);
  // Hatches.
  let cell = vec2f(13.5, 5.0);
  let id = floor(uv / cell);
  let q = (fract(uv / cell) - 0.5) * cell - (vec2f(hash21(id), hash21(id + 9.0)) - 0.5) * vec2f(6.0, 1.6);
  if (hash21(id + 4.0) > 0.45 && abs(q.x) < 1.6 && abs(q.y) < 1.2) {
    let edge = length(max(abs(q) - vec2f(0.55, 0.28), vec2f(0.0))) - 0.18;
    colour *= 1.0 - 0.8 * line(edge, 0.05, pixel);
    let stripe = saturate((0.06 - abs(q.y + 0.68)) / pixel + 0.5) * step(abs(q.x), 0.7);
    colour = mix(colour, select(vec3f(0.45, 0.10, 0.03), vec3f(0.05, 0.08, 0.20), hash21(id + 6.0) > 0.5), stripe * resolved(0.12, pixel) * 0.9);
    // Letters too small to read.
    let letters = step(0.35, hash21(vec2f(floor(q.x / 0.05), id.x))) * step(abs(q.y - 0.62), 0.045) * step(abs(q.x), 0.38);
    colour *= 1.0 - 0.7 * letters * resolved(0.08, pixel);
  }
  return vec4f(colour, 0.36 + 0.24 * worn + 0.1 * plate.tone);
}
