// The paint of the aircraft, and how their skins are put together. Body space: +x right wing, +y up, -z nose.

const WHITE = vec3f(0.53, 0.52, 0.495);
const RED = vec3f(0.56, 0.045, 0.025);
const NAVY = vec3f(0.016, 0.03, 0.078);

/// Antialiased step at zero.
fn edge(x: f32) -> f32 {
  let w = max(fwidth(x), 1e-4);
  return smoothstep(-w, w, x);
}

/// Antialiased line of a given half width around zero, fading out where it is thinner than a pixel.
fn line(x: f32, halfWidth: f32) -> f32 {
  let w = max(fwidth(x), 1e-4);
  return falloff(halfWidth, halfWidth + w, abs(x)) * min(halfWidth * 2.0 / w, 1.0);
}

/// Distance to a rectangle with round corners, negative inside.
fn pane(p: vec2f, half: vec2f, corner: f32) -> f32 {
  let q = abs(p) - half + corner;
  return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0) - corner;
}

/// Distance to the outline of a letter of height 1 around the origin: C, L, -, O, U, D, 0 and 7.
fn letter(p: vec2f, kind: i32) -> f32 {
  let stroke = 0.085;
  if (kind == 1) { return min(max(abs(p.x + 0.23) - stroke, abs(p.y) - 0.5), max(abs(p.y + 0.415) - stroke, abs(p.x) - 0.31)); }
  if (kind == 2) { return max(abs(p.y) - stroke, abs(p.x) - 0.2); }
  if (kind == 7) { return min(max(abs(p.y - 0.415) - stroke, abs(p.x) - 0.31), max(abs(p.x - 0.45 * p.y - 0.02) - 1.1 * stroke, abs(p.y) - 0.5)); }
  let corner = select(0.2, 0.0, kind == 5 && p.x < 0.0);
  let bowl = abs(pane(vec2f(p.x, select(p.y, min(p.y, 0.0), kind == 4)), vec2f(0.23, 0.415), corner)) - stroke;
  if (kind == 0) { return max(bowl, min(p.x, 0.17 - abs(p.y))); }
  return max(bowl, p.y - 0.5);
}

/// Letters in units of their height, the first one around the origin.
fn lettering(p: vec2f, letters: vec4i, last: i32) -> f32 {
  let i = clamp(i32(floor(p.x / 0.82 + 0.5)), 0, 5);
  let kind = select(select(last, letters[min(i, 3)], i < 4), 5, i == 5);
  return edge(-letter(p - vec2f(0.82 * f32(i), 0.0), kind));
}

fn cloudEmblem(q: vec2f) -> f32 {
  let puffs = min(length(q - vec2f(-0.05, 0.04)) - 0.17, min(length(q - vec2f(0.15, -0.02)) - 0.12, length(q - vec2f(-0.2, -0.04)) - 0.1));
  return max(puffs, -0.12 - q.y);
}

/// A white cloud on a red disc of radius 0.42.
fn roundel(under: vec3f, q: vec2f) -> vec3f {
  return mix(mix(under, RED, edge(0.42 - length(q))), WHITE, edge(-cloudEmblem(q)));
}

/// Paint, and how the skin is put together.
struct Livery {
  color: vec3f,
  // Canopy frames.
  frame: f32,
  // Gaps between panels, and rows of rivets.
  seams: f32,
  rivets: f32,
  // A different number for each panel.
  panel: vec2f,
  // Rough paint without a gloss.
  matt: f32,
}

/// Rivets either side of a seam `off` metres away, `along` metres down its length.
fn rivetRow(off: f32, along: f32) -> f32 {
  let q = vec2f(abs(off) - 0.018, (fract(along / 0.045) - 0.5) * 0.045);
  let pixel = max(fwidth(along), 1e-4);
  return falloff(0.0035, 0.0045 + 0.5 * pixel, length(q)) * falloff(0.004, 0.016, pixel);
}

/// Distance to the nearest line of a set `spacing` apart, in the units of x.
fn nearest(x: f32, spacing: f32) -> f32 { return (fract(x / spacing) - 0.5) * spacing; }

fn propellerLivery(p: vec3f, uv: vec2f, top: bool, wing: bool, fin: bool) -> Livery {
  let s = abs(p.x);
  let nose = edge(-2.55 - p.z);
  let cheat = edge(0.095 - abs(p.y - 0.02 - 0.05 * p.z)) * (1.0 - nose) * edge(2.9 - p.z);
  let cockpit = edge(1.0 - length(vec2f(s / 0.36, (p.z + 0.1) / 1.0))) * step(abs(p.y - 0.46), 0.26);
  let side = lettering(vec2f(-sign(p.x) * (p.z - 2.15) + 0.41, p.y + 0.08) / 0.2, vec4i(0, 1, 2, 3), 4);
  let glare = edge(0.27 - s) * edge(-1.3 - p.z) * step(0.3, p.y);
  let wingText = lettering(vec2f(p.x - 1.35, -p.z - 0.3) / 0.52, vec4i(0, 1, 2, 3), 4) * f32(top && p.x > 0.0);
  let walk = edge(0.13 - abs(s - 0.78)) * edge(0.62 - abs(p.z + 0.35)) * f32(top);

  var skin = Livery(vec3f(0.0), max(line(p.z + 0.85, 0.02), line(p.z - 0.6, 0.02)), 0.0, 0.0, vec2f(0.0), 0.0);
  let body = mix(mix(mix(WHITE, RED, nose), NAVY, max(max(cheat, side * step(0.9, p.z)), glare)), vec3f(0.02), cockpit);
  let wings = mix(mix(mix(WHITE, RED, edge(s - 4.16)), NAVY, max(line(s - 3.86, 0.1), wingText)), vec3f(0.03), walk);
  let fins = mix(WHITE, RED, edge(p.y - 0.99));
  skin.color = select(select(body, fins, fin), wings, wing);
  skin.matt = select(max(cockpit, glare), walk, wing);
  let foil = wing || fin;
  skin = jointed(skin, select(p.z, uv.y, foil), select(0.68, 0.58, foil), select(p.y - vec3f(0.33, -0.36, 9.0), (uv.x - vec3f(0.08, 0.3, 0.55)) * 1.6, foil),
    select(atan2(p.y, p.x) * 0.6, uv.x * 1.6, foil));
  // Two latched halves of the cowling, and its flaps.
  let flaps = line(nearest(atan2(p.y, p.x), 0.3), 0.012) * step(abs(p.z + 2.66), 0.1);
  let cowl = max(line(p.z + 2.76, 0.003), max(line(p.y + 0.1, 0.003) * step(p.z, -2.55), flaps));
  if (!foil) { skin.seams = max(skin.seams * step(-2.55, p.z), cowl); }
  return skin;
}

fn jetLivery(p: vec3f, uv: vec2f, top: bool, wing: bool, fin: bool) -> Livery {
  let s = abs(p.x);
  // An arrowhead whose edges run parallel to the leading edges.
  let arrow = p.z - 1.067 * s + 1.9;
  let stripe = arrow - select(0.0, 5.7, wing && p.z > 4.2);
  let base = mix(mix(WHITE, RED, edge(stripe)), NAVY, edge(stripe - 0.28));
  let glare = edge(0.65 + 0.05 * p.z - s) * edge(-5.6 - p.z) * edge(p.y + 0.12);
  let cockpit = edge(1.0 - length(vec2f(s / 0.36, (p.z + 4.55) / 1.1))) * step(abs(p.y - 0.45), 0.25);
  let number = lettering(vec2f(-sign(p.x) * (p.z + 5.15) + 0.17, p.y + 0.16) / 0.42, vec4i(3, 7, 7, 7), 7) * step(abs(p.z + 5.15), 0.38);
  let body = mix(mix(base, NAVY, max(glare, number)), vec3f(0.02), cockpit);
  let wings = mix(roundel(base, select(vec2f(9.0), vec2f(p.x + 2.85, 2.55 - p.z) * 0.85, top)), RED, edge(s - 4.98));
  var fins = mix(NAVY, WHITE, edge(uv.y - 1.92));
  fins = roundel(mix(fins, RED, edge(uv.y - 2.05)), vec2f(p.z - 5.0, uv.y - 1.2));

  var skin = Livery(vec3f(0.0), line(p.z + 5.45 + 0.25 * (p.y - 0.5), 0.035), 0.0, 0.0, vec2f(0.0), 0.0);
  skin.color = select(select(body, fins, fin), wings, wing);
  skin.matt = select(max(cockpit, glare), 0.0, wing || fin);
  let foil = wing || fin;
  skin = jointed(skin, select(p.z, uv.y, foil), select(0.86, 0.76, foil), select(p.y - vec3f(0.34, -0.3, 9.0), (uv.x - vec3f(0.12, 0.34, 0.56)) * 3.0, foil),
    select(atan2(p.y, p.x) * 0.6, uv.x * 3.0, foil));
  // Saw-toothed doors of the landing gear on the flat underside.
  let saw = 0.05 * abs(fract(p.x / 0.12) - 0.5);
  let doors = max(line(p.z - 2.3 + saw, 0.005), line(p.z - 0.4 - saw, 0.005)) * step(0.62, s) * step(s, 1.4);
  let hinges = line(s - 1.0, 0.005) * step(abs(p.z - 1.35), 0.95);
  if (!foil && p.y < -0.4) { skin.seams = max(skin.seams, 1.6 * max(doors, hinges)); }
  return skin;
}

/// What the crew wears, around the middle of a head: a suit with straps, a headset, and a hat, which may be a
/// `helmet` with a visor. Behind them are their seats.
fn crewFinish(q: vec3f, suit: vec3f, hat: vec3f, strap: vec3f, helmet: f32) -> Finish {
  let s = abs(q.x);
  let black = vec3f(0.013);
  let skin = Finish(vec3f(0.42, 0.23, 0.15), 0.6, 0.0, 0.0);
  if (q.z > 0.165) { return Finish(select(vec3f(0.34, 0.3, 0.25), black, s < 0.1), 0.7, 0.0, 0.0); }
  if (q.y > -0.17) {
    if (s > 0.092 + 0.03 * helmet) { return Finish(black, 0.5, 0.0, 0.5); }
    if (q.z < -0.06 && abs(q.y - 0.005 + 0.05 * helmet) < 0.024 + 0.06 * helmet) { return Finish(black, 0.1, 0.0, 1.0); }
    if (q.y > 0.035 + 0.25 * max(-q.z - 0.1, 0.0) || q.z > 0.05 || s * helmet > 0.07) { return Finish(hat, 0.6, 0.0, helmet); }
    return skin;
  }
  if (q.z < -0.325 && s < 0.17 && q.y > -0.5) { return skin; }
  return Finish(mix(suit, strap, falloff(0.018, 0.024, abs(s - 0.075)) * step(abs(q.z + 0.02), 0.07)), 0.9, 0.0, 0.0);
}

/// Adds the seams of a skin: ribs or frames `spacing` metres apart at `at`, and up to three spars or
/// stringers that lie `off` metres away. `along` runs down the ribs.
fn jointed(livery: Livery, at: f32, spacing: f32, off: vec3f, along: f32) -> Livery {
  var skin = livery;
  let rib = nearest(at, spacing);
  let d = abs(off);
  let spar = min(d.x, min(d.y, d.z));
  skin.seams = max(line(rib, 0.003), line(spar, 0.003));
  skin.rivets = max(rivetRow(rib, along), rivetRow(spar, at));
  skin.panel = vec2f(floor(at / spacing), dot(step(vec3f(0.0), off), vec3f(1.0)));
  return skin;
}
