// The solar petals: eight sails of film on a mast and ribs, folded in pleats like a paper umbrella.
// All of their shape comes from numbers, so that they can open.

const PETAL_LENGTH = 60.0;
const PETAL_HALF = 8.6;
const PETAL_RIBS = 15.0;
/// The ribs sweep towards the tip, by metres per metre of width.
const RIB_SWEEP = 0.55;
const FILM_ALONG = 75u;
const PLEATS = 12.0;
const FILM_ACROSS = 48u;
const BAR_STEPS = 16u;
const BAR_SIDES = 5u;

/// Half the width from root to tip. Near the root, a petal keeps to its eighth of the circle, however it turns.
fn petalWidth(u: f32) -> f32 {
  let leaf = PETAL_HALF * pow(max(sin(PI * pow(saturate(u), 0.82)), 0.0), 0.72) + 0.16 * (1.0 - u);
  let eighth = 0.39 * (2.9 + 0.97 * PETAL_LENGTH * u);
  let near = max(1.0 - abs(leaf - eighth), 0.0);
  return min(leaf, eighth) - 0.25 * near * near;
}

struct PetalPoint { p: vec3f, along: vec3f, across: vec3f, normal: vec3f }

/// A place on petal `k`: `u` from root to tip, `x` metres from the mast on the open sail, `lift` metres off the film.
fn petalAt(k: u32, u: f32, x: f32, lift: f32) -> PetalPoint {
  let shape = scene.petals[k];
  let a = (f32(k) + 0.5) * PI / 4.0;
  let out = vec3f(cos(a), 0.0, sin(a));
  let side = vec3f(-sin(a), 0.0, cos(a));
  let up = vec3f(0.0, 1.0, 0.0);
  // The mast is an arc: its elevation changes evenly along it.
  let s = u * PETAL_LENGTH;
  let e0 = shape.x;
  let bend = shape.w / PETAL_LENGTH;
  let e = e0 + bend * s;
  var reach = vec2f(cos(e0), sin(e0)) * s;
  if (abs(bend) > 1e-5) { reach = vec2f(sin(e) - sin(e0), cos(e0) - cos(e)) / bend; }
  let along = out * cos(e) + up * sin(e);
  let flat = up * cos(e) - out * sin(e);
  // Twist towards the sun, which starts behind a short neck.
  let twist = shape.z * smoothstep(0.0, 0.10, u);
  let across = side * cos(twist) + flat * sin(twist);
  let normal = flat * cos(twist) - side * sin(twist);
  // Pleats: what they take from the width, they add in depth.
  let fold = shape.y;
  let half = max(petalWidth(u), 0.05);
  let v = x / half;
  let pleat = abs(fract(v * PLEATS * 0.5) * 2.0 - 1.0) - 0.5;
  // Open, the film billows a little between mast and rim, and hangs through between the ribs.
  let rib = (s - RIB_SWEEP * abs(x)) / PETAL_LENGTH * PETAL_RIBS;
  let sag = sq(sin(PI * rib)) * 0.10 * (1.0 - fold) * (1.0 - v * v);
  let cup = 0.030 * x * x * (1.0 - fold);
  let depth = pleat * half / PLEATS * 1.6 * sin(fold * 1.5) + cup - sag;
  let narrow = max(cos(fold * 1.49), 0.0);
  let p = scene.flower + scene.flowerScale * (out * (2.9 + reach.x) + up * (8.1 + reach.y) + across * x * narrow + normal * (depth + lift));
  return PetalPoint(p, along, across, normal);
}

struct PetalVarying {
  @builtin(position) position: vec4f,
  @location(0) p: vec3f,
  @location(1) normal: vec3f,
  @location(2) along: vec3f,
  // Along the mast and across in metres.
  @location(3) @interpolate(perspective, centroid) at: vec2f,
  // Radius of a bar in pixels; 2 for film.
  @location(4) cover: f32,
  @location(5) @interpolate(flat, either) petal: u32,
}

fn ribStart(i: f32) -> f32 { return (i + 0.6) / PETAL_RIBS; }

fn petalVertexOf(vertex: u32, k: u32) -> PetalVarying {
  var out: PetalVarying;
  out.petal = k;
  let film = (FILM_ALONG + 1u) * (FILM_ACROSS + 1u);
  if (vertex < film) {
    let u = f32(vertex / (FILM_ACROSS + 1u)) / f32(FILM_ALONG);
    let v = f32(vertex % (FILM_ACROSS + 1u)) / f32(FILM_ACROSS) * 2.0 - 1.0;
    let x = v * petalWidth(u);
    let c = petalAt(k, u, x, 0.0);
    let e = 0.15;
    let dx = petalAt(k, u, x + e, 0.0).p - c.p;
    let du = petalAt(k, u + 0.004, x, 0.0).p - c.p;
    let n = normalize(cross(du, dx));
    out.p = c.p;
    out.normal = n * sign(dot(n, c.normal) + 1e-6);
    out.along = c.along;
    out.at = vec2f(u * PETAL_LENGTH, x);
    out.cover = 2.0;
    out.position = project(c.p);
    return out;
  }
  // Bars: the mast, a rib to each side, and cords along both rims.
  let rest = vertex - film;
  let bar = rest / ((BAR_STEPS + 1u) * BAR_SIDES);
  let t = f32((rest / BAR_SIDES) % (BAR_STEPS + 1u)) / f32(BAR_STEPS);
  let around = f32(rest % BAR_SIDES) / f32(BAR_SIDES) * 2.0 * PI;
  var u = t;
  var x = 0.0;
  var radius = mix(0.13, 0.03, t);
  let sign = select(-1.0, 1.0, bar % 2u == 0u);
  if (bar >= 1u && bar < 31u) {
    let start = ribStart(f32((bar - 1u) / 2u));
    // Up to where it meets the rim.
    var reach = PETAL_HALF;
    for (var i = 0; i < 4; i++) { reach = petalWidth(start + RIB_SWEEP * reach / PETAL_LENGTH); }
    x = sign * t * reach;
    u = min(start + RIB_SWEEP * t * reach / PETAL_LENGTH, 1.0);
    radius = mix(0.034, 0.010, t);
  } else if (bar >= 31u) {
    // More of its steps are at the ends, where the rim is curved.
    u = smoothstep(0.0, 1.0, t);
    x = sign * petalWidth(u);
    radius = 0.012;
  }
  let c = petalAt(k, u, x, -0.03 - radius * 0.5);
  let distance = length(c.p);
  let pixel = frame.pixelAngle * distance;
  let shown = max(radius * scene.flowerScale, THINNEST * pixel);
  let axis = select(normalize(c.across + c.along * 0.5 * sign), c.along, bar == 0u || bar >= 31u);
  let b1 = c.normal;
  let b2 = normalize(cross(axis, b1));
  let n = b1 * cos(around) + b2 * sin(around);
  // A bar that is drawn wider still ends at the film, instead of coming through it here and there.
  out.p = c.p + n * shown - c.normal * (shown - radius * scene.flowerScale);
  out.normal = wireNormal(n, c.p, radius * scene.flowerScale / pixel);
  out.along = axis;
  out.at = vec2f(u * PETAL_LENGTH, x);
  out.cover = radius * scene.flowerScale / pixel;
  out.position = project(out.p);
  return out;
}

@vertex
fn petalVertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) k: u32) -> PetalVarying {
  return petalVertexOf(vertex, k);
}

@vertex
fn petalShadowVertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) k: u32) -> @builtin(position) vec4f {
  return castAt(petalVertexOf(vertex, k).p);
}

/// Like `line`, for lines that repeat.
fn lines(x: f32, period: f32, wide: f32, pixel: f32) -> f32 {
  let d = (fract(x / period + 0.5) - 0.5) * period;
  return mix(line(d, wide, pixel), wide / period, smoothstep(0.25, 0.6, pixel / period));
}

/// Share of light of three wavelengths that a film of `depth` micrometres mirrors.
fn interference(depth: f32, cosine: f32) -> vec3f {
  let inner = sqrt(1.0 - (1.0 - cosine * cosine) / (2.05 * 2.05));
  let phase = 2.0 * PI * 2.05 * depth * inner / vec3f(0.62, 0.545, 0.455);
  return 0.5 - 0.5 * cos(2.0 * phase);
}

/// Masts, ribs and cords, where they are thinner than a pixel in part transparent.
@fragment
fn barFragment(v: PetalVarying) -> @location(0) vec4f {
  let view = -normalize(v.p);
  let n = normalize(v.normal);
  let sun = thingLight[u32(scene.flowerThing)].rgb;
  let air = airNear(v.p, u32(scene.flowerThing));
  let shadow = shadowAt(v.p, n);
  let s = Surface(vec3f(0.05), wireRoughness(0.4, v.cover), vec3f(0.62, 0.52, 0.38), n, vec3f(0.0));
  let nv = max(dot(n, view), 0.05);
  var light = mirrored(s.mirror, s.rough, nv) * environment(reflect(-view, n), s.rough) + s.albedo * irradiance(n) / PI;
  light += sun * shadow * (s.albedo / PI * max(dot(n, scene.light), 0.0) + highlight(s, n, view, scene.light));
  light += LAMP * lampLevel() * 0.12 * exp(-v.at.x / 5.0);
  return vec4f((light * air.through + air.light) * frame.exposure, 1.0) * saturate(v.cover / THINNEST);
}

@fragment
fn filmFragment(v: PetalVarying) -> @location(0) vec4f {
  let distance = length(v.p);
  let view = -v.p / distance;
  let n = normalize(v.normal);
  let sun = thingLight[u32(scene.flowerThing)].rgb;
  let air = airNear(v.p, u32(scene.flowerThing));
  let front = dot(n, view) > 0.0;
  let facing = select(-n, n, front);
  let pixel = distance * frame.pixelAngle / max(abs(dot(n, view)), 0.08) / scene.flowerScale;
  let x = v.at.y;
  let along = v.at.x;
  // Cells of 0.6 m by 1.2 m between the ribs, on a carrier that shows in the seams. Four of them make a panel.
  let slant = along - RIB_SWEEP * abs(x);
  let ribPeriod = PETAL_LENGTH / PETAL_RIBS;
  let rib = slant / ribPeriod - 0.6;
  let cellId = vec2f(floor(slant / 0.6), floor(x / 1.2));
  let tone = mix(0.5, hash21(cellId + f32(v.petal) * 17.0), resolved(0.6, pixel));
  let gaps = max(lines(slant, 0.6, 0.014, pixel), lines(x, 1.2, 0.014, pixel));
  let panels = max(lines(slant, 1.2, 0.040, pixel), lines(x, 2.4, 0.050, pixel));
  let wires = lines(x, 0.10, 0.0035, pixel);
  // What holds the film: webbing on the ribs and the mast, and cords in between that pull at it.
  let webbing = max(lines(slant - 0.6 * ribPeriod, ribPeriod, 0.11, pixel), line(x, 0.30, pixel));
  let cords = lines(slant - 0.1 * ribPeriod, ribPeriod * 0.5, 0.022, pixel);
  // Wrinkles that run from the ribs, where the film is held, and long soft waves.
  let hold = exp(-sq(sin(PI * rib)) * 6.0);
  let creases = noise3(vec3f(x * 2.2, slant * 0.5, f32(v.petal) * 5.0)) - 0.5;
  let waves = noise3(vec3f(along * 0.21, x * 0.33, f32(v.petal) * 9.0)) - 0.5;
  let tension = creases * 0.05 * (0.35 + hold) + waves * 0.03;
  let across = normalize(cross(v.along, facing));
  let m = normalize(facing + across * tension + v.along * tension * 0.6);
  let nv = max(dot(m, view), 0.04);

  // Its thickness drifts over the sail, and with it the colour: indigo seen straight on, violet and copper aslant and
  // towards the rims.
  let drift = noise3(vec3f(along * 0.045, x * 0.09, f32(v.petal) * 3.0)) - 0.5;
  let width = max(petalWidth(along / PETAL_LENGTH), 0.1);
  let rim = min(abs(x) / width, 1.0);
  let depth = 0.151 - 0.034 * rim * rim * rim + 0.006 * drift + 0.0045 * (tone - 0.5);
  let colour = interference(depth, nv);
  var s: Surface;
  if (front) {
    s.albedo = vec3f(0.004, 0.005, 0.014) * (0.8 + 0.4 * tone);
    s.mirror = 0.016 + 0.24 * colour;
    s.rough = 0.22 + 0.03 * tone;
  } else {
    // From behind, dark metal under a clear film.
    s.albedo = vec3f(0.020, 0.012, 0.007);
    s.mirror = vec3f(0.17, 0.105, 0.060) * (0.9 + 0.2 * tone);
    s.rough = 0.27;
  }
  let metalLines = saturate(wires * 0.8 + webbing);
  s.mirror *= 1.0 - 0.75 * panels;
  s.albedo = mix(s.albedo, vec3f(0.12, 0.09, 0.05), metalLines * select(0.35, 1.0, front));
  s.mirror = mix(s.mirror, vec3f(0.75, 0.58, 0.34), metalLines * select(0.4, 1.0, front));
  s.normal = m;
  var light = mirrored(s.mirror, s.rough, nv) * environment(reflect(-view, m), s.rough) + s.albedo * irradiance(m) / PI;
  let cosine = dot(m, scene.light);
  // As soft as the sun makes the edges of what is some 20 m away.
  let away = facing * select(-1.0, 1.0, cosine > 0.0);
  let shadow = 0.5 * (softShadowAt(v.p, away, 2.4) + softShadowAt(v.p, away, 6.0));
  if (cosine > 0.0) {
    // Where another petal is before the sun, some light still comes through that one, amber and uneven, and shows cells
    // and veins. More of it gets around the edge. Without it, the petal would seem bitten off.
    let seeping = vec3f(0.0021, 0.0010, 0.0005) * (0.35 + 1.3 * tone) * (0.75 + 0.9 * waves) + 0.0035 * colour * shadow;
    light += sun * (1.0 - shadow) * cosine * (seeping * (1.0 - 0.8 * panels) + vec3f(0.0060, 0.0036, 0.0018) * metalLines);
    light += sun * shadow * (s.albedo / PI * cosine + min(highlight(s, m, view, scene.light), s.mirror * 3.0));
  } else {
    // Light from behind. It passes the more amber film the more it is aslant, and the film is thinner towards the rim.
    // Little of it gets through the cells; the seams between them glow.
    let thick = (1.25 - 0.75 * rim * rim + 0.5 * drift + 0.10 * (tone - 0.5)) * (0.65 + 0.35 / max(-cosine, 0.12)) + 1.6 * tension;
    let amber = exp(-vec3f(0.55, 1.35, 3.1) * thick);
    let seams = max(gaps * 0.55, panels);
    let clear = mix(0.030, 0.62, seams) * (1.0 - 0.92 * webbing) * (1.0 - 0.75 * cords) * (1.0 - 0.3 * wires);
    // Most goes nearly straight on, so that the sun shows as a hot, blurred spot.
    let angle = 1.0 - dot(-view, scene.light);
    let ahead = 0.16 / PI + 0.35 * exp(-angle / 0.05) + 9.0 * exp(-angle / 0.0016);
    light += sun * shadow * amber * clear * ahead * smoothstep(0.0, 0.12, -cosine);
    // The hem is a clear band.
    let hem = saturate((0.09 - max(width - abs(x), 0.0)) / pixel + 0.5) * saturate(0.09 / pixel);
    light += sun * shadow * hem * vec3f(0.14, 0.075, 0.03);
  }
  // Light of the Earth, on the film and through it.
  light += irradiance(-m) / PI * vec3f(0.030, 0.015, 0.006);
  light += irradiance(m) / PI * select(vec3f(0.050, 0.030, 0.016), vec3f(0.030, 0.026, 0.050), front);
  // Lamps of the climber on what is near them.
  light += LAMP * lampLevel() * (s.albedo * 2.0 + s.mirror * 0.5) * exp(-along / 5.0) * select(0.8, 1.0, front);
  return vec4f((light * air.through + air.light) * frame.exposure, 1.0);
}
