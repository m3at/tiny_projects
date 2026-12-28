// The paint and the materials of the water bomber.

// Purer than the primaries of a screen, hence the light that they take away. It cancels the sky that dulls them.
const SIGNAL_YELLOW = vec3f(0.84, 0.335, -0.04);
const SIGNAL_RED = vec3f(0.36, -0.012, -0.02);
const BLACK = vec3f(0.006);

/// Distance to a line between two points.
fn capsule(p: vec2f, a: vec2f, b: vec2f) -> f32 {
  let along = b - a;
  return length(p - a - along * saturate(dot(p - a, along) / dot(along, along)));
}

/// The number of the aircraft, in units of its height. The first digit is around the origin.
fn number41(p: vec2f) -> f32 {
  let four = min(capsule(p, vec2f(0.1, -0.41), vec2f(0.1, 0.41)), min(capsule(p, vec2f(-0.27, -0.14), vec2f(0.27, -0.14)), capsule(p, vec2f(-0.27, -0.14), vec2f(0.1, 0.41))));
  let one = min(capsule(p, vec2f(0.76, -0.41), vec2f(0.76, 0.41)), capsule(p, vec2f(0.76, 0.41), vec2f(0.58, 0.25)));
  return edge(0.09 - min(four, one));
}

/// How far a point is inside the curve that runs along the hull and turns up the fin.
fn insideSweep(p: vec3f) -> f32 {
  let above = p.y + 0.03 + 0.45 * sq(saturate((-3.9 - p.z) / 3.8));
  let ahead = (9.28 + 0.27 * p.y - p.z) * 0.965;
  return 1.3 - length(max(1.3 - vec2f(above, ahead), vec2f(0.0)));
}

/// Along the side of the aircraft in reading direction, from `z` on.
fn onSide(p: vec3f, z: f32, y: f32, size: f32, width: f32) -> vec2f {
  return vec2f(-sign(p.x) * (p.z - z) + 0.5 * width, p.y - y) / size;
}

/// Whether a point is on the side of the hull.
fn onFlank(p: vec3f) -> f32 { return f32(abs(p.x) < 1.4 && abs(p.x) > 0.6 && p.y < 0.85); }

/// Distance to the nearest window behind the flight deck.
fn cabinWindows(p: vec3f) -> f32 {
  return min(min(pane(vec2f(p.z + 3.95, p.y - 0.06), vec2f(0.15, 0.17), 0.07), pane(vec2f(p.z + 0.95, p.y - 0.06), vec2f(0.12, 0.15), 0.06)),
    min(length(vec2f(p.z - 2.68, p.y - 0.17)) - 0.22, pane(vec2f(p.z - 4.2, p.y - 0.15), vec2f(0.14, 0.17), 0.07)));
}

fn scooperLivery(p: vec3f, uv: vec2f, top: bool, wing: bool, fin: bool) -> Livery {
  let s = abs(p.x);
  let sweep = insideSweep(p);
  let stripes = mix(SIGNAL_RED, WHITE * 1.25, edge(0.06 - abs(sweep - 0.06)));
  let striped = edge(0.15 - abs(sweep - 0.06));

  // The hull: red below a line that follows the chines.
  let bow = saturate((p.z + 7.85) / 3.3);
  let chine = select(-1.29 + 0.072 * (p.z - 0.6), -0.6 - 1.0 * (1.0 - pow(1.0 - bow, 2.2)), p.z < 0.6);
  let floatBow = 1.0 - saturate((p.z + 1.4) / 2.9);
  let water = edge(select(chine, -0.53 + 0.56 * sq(floatBow), s > 11.0) - p.y);
  let hood = edge(sweep - 0.22) * edge(0.3 - p.y) * edge(-4.5 - p.z) * f32(p.y > -0.7);
  var hull = mix(mix(SIGNAL_YELLOW, stripes, striped * f32(s < 1.5 && p.y < 1.1 && p.z > -7.66)), BLACK, hood);
  hull = mix(hull, SIGNAL_RED, water);
  let nose = edge(0.24 - length(p - vec3f(0.0, -0.62, -7.86)));
  hull = mix(hull, BLACK, nose);
  let start = onSide(p, 6.25, -0.5, 0.5, 1.64);
  let word = lettering(start, vec4i(0, 1, 3, 4), 5) * step(start.x, 3.7);
  let code = onSide(p, 10.75, 0.45, 0.24, 1.0);
  let registration = max(lettering(code, vec4i(0, 1, 2, 3), 3) * step(code.x, 2.9), number41(code - vec2f(3.28, 0.0)));
  let writing = max(max(word, registration * f32(p.z > 8.0)), number41(onSide(p, -5.35, -0.82, 0.62, 0.47)) * f32(p.z < -3.0));
  hull = mix(hull, BLACK, writing * f32(s < 1.5));
  // Doors, windows, and the wells of the main wheels.
  let left = f32(p.x < 0.0);
  let door = pane(vec2f(p.z + 3.85, p.y + 0.27), vec2f(0.54, 0.68), 0.12);
  let hatch = pane(vec2f(p.z - 4.0, p.y + 0.04), vec2f(0.5, 0.55), 0.04);
  let outlines = max(line(door, 0.02) * left, line(hatch, 0.018));
  let windows = cabinWindows(p);
  let well = pane(vec2f(p.z - 1.1, p.y + 0.42), vec2f(0.32, 1.12), 0.03);
  let side = onFlank(p);
  hull = mix(hull, BLACK, side * max(outlines, edge(-windows)));
  hull = mix(hull, WHITE * 0.7, side * line(windows - 0.025, 0.018));
  hull = mix(hull, vec3f(0.02), side * edge(-well));
  // What the open doors of the tanks show, and the floor of the flight deck.
  let bottom = p.y + 2.2 - 0.409 * s;
  let bay = step(-0.012, bottom) * edge(0.35 - abs(s - 0.48)) * edge(1.34 - abs(p.z + 0.97)) * step(p.y, -1.72);
  let deck = step(abs(p.y - 0.12), 0.002) * step(p.z, -3.7) * step(s, 1.24);
  hull = mix(hull, vec3f(0.015), max(bay, deck));

  // The engines: a red flash with a white edge, and the emblem.
  let flash = p.y - 1.62 - 0.05 * p.z;
  var cowl = mix(SIGNAL_YELLOW, mix(WHITE * 1.25, SIGNAL_RED, edge(0.1 - abs(flash))), edge(0.135 - abs(flash)) * edge(p.z + 2.6 + 2.0 * flash));
  cowl = roundel(cowl, vec2f(-sign(p.x) * (p.z + 1.7), p.y - 2.2) * 1.35);
  let engine = s > 1.5 && s < 5.0 && p.y > 1.0;
  let body = select(hull, cowl, engine);

  // Red tips, and red boots on the leading edges with a black strap every now and then.
  let tail = p.z > 7.0;
  let tip = edge(s - select(12.35, 4.45, tail));
  let strap = line(nearest(select(s, p.y, fin), 0.74), 0.045);
  let boot = edge(select(0.1, 0.085, tail) - uv.x) * edge(s - select(9.25, 0.4, tail));
  let bold = vec2f(p.x + 10.9, 0.55 - p.z) / 1.5;
  let below = vec2f(9.4 - p.x, 0.55 - p.z) / 1.3;
  let wingNumber = select(number41(below), number41(bold), top) * f32(!tail);
  let walk = edge(-pane(vec2f(s - 1.95, uv.x - 0.4), vec2f(0.42, 0.26), 0.02)) * f32(top && !tail);
  var wings = mix(SIGNAL_YELLOW, vec3f(0.1), walk);
  wings = mix(mix(wings, BLACK, wingNumber), mix(SIGNAL_RED, BLACK, strap * boot), max(tip, boot));
  let aft = edge(uv.x - 0.9) * edge(p.y - 1.25);
  let finBoot = edge(0.13 - uv.x) * edge(p.y - 1.05);
  var fins = mix(SIGNAL_YELLOW, stripes, striped);
  fins = mix(fins, SIGNAL_RED, max(finBoot * (1.0 - strap), aft));
  fins = mix(fins, BLACK, number41(onSide(p, 11.28, 5.6, 0.4, 0.3)) * step(5.0, p.y));
  fins = select(fins, SIGNAL_YELLOW, s > 1.0);

  var skin = Livery(vec3f(0.0), 1.0, 0.0, 0.0, vec2f(0.0), 0.0);
  skin.color = select(select(body, fins, fin), wings, wing);
  skin.matt = select(max(max(hood, bay), max(deck, side * edge(-well))), walk, wing) * f32(!fin);

  // Glazing: a windscreen of two panes, two windows on either side, and one above each seat.
  let slant = p.z - 0.62 * (p.y - 0.3);
  let height = abs(p.y - 0.565) - 0.245;
  let post = 0.85 - 0.15 * p.y;
  let windscreen = max(height, max(0.028 - s, s - post + 0.05));
  let quarter = max(height, max(post + 0.02 - s, abs(slant + 5.76) - 0.3));
  let rear = max(max(height, abs(slant + 4.98) - 0.42), slant - 0.9 * abs(p.y - 0.5) + 4.56);
  let brow = max(abs(p.z + 5.1) - 0.3, abs(s - 0.62) - 0.15) + 0.6 * step(p.y, 0.96);
  skin.frame = 1.0 - edge(-min(min(windscreen, quarter), min(rear, brow)));

  let foil = wing || fin;
  skin = jointed(skin, select(p.z, uv.y, foil), select(0.61, 0.74, foil), select(p.y - select(vec3f(0.6, -0.68, -1.3), vec3f(2.35, 1.4, 9.0), engine), (uv.x - vec3f(0.14, 0.42, 0.6)) * 3.0, foil),
    select(p.y, uv.x * 3.0, foil));
  // Gaps around the flaps and below them, and the lids of tanks.
  let flap = max(line(uv.x - 0.73, 0.003), line(s - 9.2, 0.012) * step(0.73, uv.x));
  let lid = line(pane(vec2f(p.z + 0.4, p.y - 2.1), vec2f(0.7, 0.32), 0.06), 0.004);
  if (wing && !tail && s < 9.21) { skin.seams = max(skin.seams, flap * select(3.0, 1.5, top)); }
  if (!foil && engine) { skin.seams = max(skin.seams, lid); }
  return skin;
}

/// Lamps in the cabin, and the glow of the instruments on the crew, which show at night.
fn scooperLamps(albedo: vec3f, material: u32, p: vec3f) -> vec3f {
  let cabin = f32(material == BODY) * onFlank(p) * falloff(-0.05, 0.0, cabinWindows(p));
  let crew = f32((material == PILOT || material == INTERIOR) && p.z < -4.5) * falloff(-6.0, -4.6, p.z);
  return frame.night * vec3f(1.0, 0.5, 0.17) * (0.04 * cabin * (0.75 + p.y) + 0.035 * albedo * crew);
}

/// What differs from the materials that all aircraft share.
fn scooperFinish(finish: Finish, material: u32, p: vec3f, n: vec3f) -> Finish {
  var out = finish;
  let s = abs(p.x);
  if (material == METAL && p.z > 1.5) {
    // Pipes tinted by the exhaust.
    out = Finish(mix(vec3f(0.34, 0.25, 0.18), vec3f(0.05), smoothstep(2.15, 2.36, p.z)), 0.45, 1.0, 0.0);
  } else if (material == METAL && p.y < 1.0 && p.y > -1.0) {
    out = Finish(vec3f(0.36), 0.5, 0.3, 0.3);
  } else if (material == METAL) {
    out.roughness = 0.24;
  } else if (material == PILOT) {
    out = crewFinish(vec3f(s - 0.46, p.y - 0.6, p.z + 5.2), vec3f(0.035, 0.05, 0.075), WHITE, SIGNAL_RED, 1.0);
  } else if (material == BODY || material == WING) {
    let grime = textureSampleLevel(detailTile, linearRepeat, vec3f(p.xy * 0.9, p.z * 0.1), 0.0);
    // Soot behind the exhausts.
    let off = vec2f(s - 3.53, p.y - 1.8);
    let soot = 0.85 * exp(-sq(off.x / 0.36)) * smoothstep(0.9, 2.2, p.z) * f32(p.z < 3.0) * (0.4 + grime.r) * smoothstep(1.3, 1.6, p.y + 0.3 * f32(material == WING));
    // Salt and silt that dried along the waterline.
    let tide = 0.2 * f32(s < 1.4) * exp(-sq((p.y + 1.25) / 0.22)) * smoothstep(0.35, 0.8, grime.g);
    out.albedo = mix(mix(out.albedo, vec3f(0.02, 0.017, 0.014), min(soot, 0.9)), vec3f(0.4, 0.37, 0.3), tide);
    // Years of salt and sun have dulled the paint, so the sky does not drown its colours.
    out.roughness = 0.65;
    out.coat *= 0.5 * (1.0 - max(min(soot, 1.0), tide));
  }
  return out;
}
