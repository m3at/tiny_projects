// The aircraft, drawn at output resolution with MSAA over the upscaled scene, so that it stays
// sharp and never ghosts. Body space: +x right wing, +y up, -z nose. The material ids are
// generated from aircraft-mesh.ts.

/// A thin trapezoid with chords along +z.
struct Caster {
  root: vec3f,
  rootChord: f32,
  span: vec3f,
  tipChord: f32,
}

/// An elliptical tube along z: where it opens, reaches its full size, begins to taper and ends.
struct Hull {
  centre: vec2f,
  size: vec2f,
  ends: vec4f,
}

struct Box {
  low: vec3f,
  high: vec3f,
}

struct AircraftUniform {
  // Rest pose in body space to camera-relative world space; 0 is the airframe itself.
  parts: array<mat4x4f, 8>,
  casters: array<Caster, 6>,
  hulls: array<Hull, 3>,
  // Bounds of the flames at present, the vapour above the wings and the vapour cone.
  volumes: array<Box, 3>,
  // Centre and radius of the starboard nozzle's exit.
  nozzle: vec4f,
  output: vec2f,
  spin: f32,
  afterburner: f32,
  vapour: f32,
  // Strength of the vapour cone around the speed of sound.
  cone: f32,
  jet: u32,
  casterCount: u32,
  hullCount: u32,
  // Mean density of the cloud at the aircraft.
  cloud: f32,
  // From 0 when dry to 1 after a while in cloud.
  wet: f32,
}

@group(0) @binding(70) var<uniform> aircraft: AircraftUniform;
@group(0) @binding(41) var<storage, read> ambient: Ambient;
@group(0) @binding(65) var scene: texture_2d<f32>;
@group(0) @binding(61) var resolvedClouds: texture_2d<f32>;
@group(0) @binding(73) var reflections: texture_2d<f32>;

// Distance of the nozzles behind the middle of the jet.
const HAZE_START = 6.9;

struct AircraftVarying {
  @builtin(position) position: vec4f,
  @location(0) world: vec3f,
  @location(1) normal: vec3f,
  @location(2) body: vec3f,
  // On wings and fins: chord fraction and distance along the span.
  @location(3) uv: vec2f,
  @location(4) @interpolate(flat) material: u32,
  // Share of its surroundings that the airframe does not hide, and of what the skin mirrors.
  @location(5) open: vec2f,
}

@vertex
fn aircraftVertex(
  @location(0) position: vec3f, @location(1) normal: vec3f, @location(2) surface: vec4f,
) -> AircraftVarying {
  let part = aircraft.parts[u32(surface.w)];
  let world = (part * vec4f(position, 1.0)).xyz;
  let mirrored = reflect(normalize(worldToBody() * world), normal);
  // Directions spread around the normal, denser near it as for a matt surface.
  let across = normalize(cross(normal, vec3f(0.31, 0.2, 0.93)));
  var open = 0.0;
  for (var i = 0; i < 6; i++) {
    let turn = f32(i) * 2.4;
    let out = sqrt((f32(i) + 0.5) / 6.0);
    let side = (across * cos(turn) + cross(normal, across) * sin(turn)) * out;
    open += airframeShadow(position + normal * 0.02, side + normal * sqrt(1.0 - out * out)) / 6.0;
  }
  return AircraftVarying(project(world), world,
    (part * vec4f(normal, 0.0)).xyz, position, surface.xy, u32(surface.z), vec2f(open, airframeShadow(position, mirrored)));
}

/// Shift of the background seen through the hot air behind the engines, in screen uv.
fn heatHaze(uv: vec2f) -> vec2f {
  if (aircraft.jet == 0u) { return vec2f(0.0); }
  let airframe = aircraft.parts[0];
  let toBody = worldToBody();
  let eye = -(toBody * airframe[3].xyz);
  let dir = toBody * viewRay(uv);
  // Where the ray comes closest to the axis of the jets.
  let crossing = eye.z - dir.z * dot(eye.xy, dir.xy) / max(dot(dir.xy, dir.xy), 1e-4);
  let axis = vec3f(0.0, 0.0, clamp(crossing, HAZE_START, HAZE_START + 16.0)) - eye;
  let range = dot(axis, dir);
  let miss = axis - dir * range;
  let behind = axis.z + eye.z - HAZE_START;
  let heat = exp(-dot(miss.xy * vec2f(0.55, 1.0), miss.xy * vec2f(0.55, 1.0)) / sq(0.6 + 0.07 * behind))
    * (1.0 - behind / 16.0) * smoothstep(0.0, 1.0, behind) * smoothstep(1.0, 7.0, range);
  if (heat < 0.01) { return vec2f(0.0); }
  let at = vec3f((eye + dir * range).xy * 0.35, behind * 0.05 - frame.time * 2.1);
  let ripple = textureSampleLevel(detailTile, linearRepeat, at, 0.0).ba - 0.5;
  return ripple * heat * (0.35 + 0.65 * aircraft.afterburner) * 0.35 / range;
}

@fragment
fn sceneBackdrop(in: FullscreenVarying) -> @location(0) vec4f {
  let color = sampleSharply(scene, in.uv + heatHaze(in.uv)).rgb;
  return vec4f(max(color, vec3f(0.0)), 1.0);
}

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

/// Distance to the outline of a letter of height 1 around the origin: C, L, -, O, U, D, 0 and 7.
fn letter(p: vec2f, kind: i32) -> f32 {
  let stroke = 0.085;
  if (kind == 1) { return min(max(abs(p.x + 0.23) - stroke, abs(p.y) - 0.5), max(abs(p.y + 0.415) - stroke, abs(p.x) - 0.31)); }
  if (kind == 2) { return max(abs(p.y) - stroke, abs(p.x) - 0.2); }
  if (kind == 7) { return min(max(abs(p.y - 0.415) - stroke, abs(p.x) - 0.31), max(abs(p.x - 0.45 * p.y - 0.02) - 1.1 * stroke, abs(p.y) - 0.5)); }
  let corner = select(0.2, 0.0, kind == 5 && p.x < 0.0);
  let q = abs(vec2f(p.x, select(p.y, min(p.y, 0.0), kind == 4))) - vec2f(0.23, 0.415) + corner;
  let bowl = abs(length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0) - corner) - stroke;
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

/// Density of facets that mirror the light; `spread` is the variance of the normal within a pixel.
fn ggx(cosH: f32, roughness: f32, spread: f32) -> f32 {
  let square = sq(sq(roughness)) + spread;
  let d = cosH * cosH * (square - 1.0) + 1.0;
  return square / (PI * d * d);
}

/// What a glossy surface sees, without the sun.
fn environment(dir: vec3f, roughness: f32) -> vec3f {
  let v = 0.5 - 0.5 * sign(dir.y) * sqrt(abs(dir.y));
  let sharp = textureSampleLevel(reflections, linearRepeat, vec2f(atan2(dir.x, -dir.z) / (2.0 * PI), clamp(v, 0.01, 0.99)), 0.0);
  let blurred = mix(ambient.ground, ambient.sky, smoothstep(-0.4, 0.4, dir.y));
  // Empty until the panorama has been rendered.
  return mix(blurred, sharp.rgb, sharp.a * falloff(0.15, 0.7, roughness));
}

/// Light left after the wings, tail, fins and hulls between a point and its source. All in body space.
fn airframeShadow(p: vec3f, sun: vec3f) -> f32 {
  var light = 1.0;
  for (var i = 0u; i < aircraft.casterCount; i++) {
    let c = aircraft.casters[i];
    // Chords run along z, so where the ray crosses the plane is a problem in xy alone.
    let q = c.root - p;
    let d = sun.x * c.span.y - sun.y * c.span.x;
    if (abs(d) < 1e-4) { continue; }
    let t = (q.x * c.span.y - q.y * c.span.x) / d;
    let u = (q.x * sun.y - q.y * sun.x) / d;
    let chord = mix(c.rootChord, c.tipChord, u);
    let z = p.z + t * sun.z - c.root.z - u * c.span.z;
    let soft = 0.02 + 0.02 * max(t, 0.0);
    let inside = min(min(z, chord - z), min(u, 1.0 - u) * length(c.span.xy));
    // Rays that start on the caster itself have to pass.
    light *= 1.0 - smoothstep(-soft, soft, inside) * smoothstep(0.1, 0.2, t);
  }
  for (var i = 0u; i < aircraft.hullCount; i++) {
    let hull = aircraft.hulls[i];
    // Where the ray comes closest to the axis, in a space where the tube is round.
    let q = (p.xy - hull.centre) / hull.size;
    let d = sun.xy / hull.size;
    let t = -dot(q, d) / max(dot(d, d), 1e-4);
    let z = p.z + t * sun.z;
    let e = hull.ends;
    let radius = sqrt(saturate((z - e.x) / (e.y - e.x))) * saturate((e.w - z) / (e.w - e.z));
    let miss = length(q + d * t);
    let soft = 0.06 + 0.04 * max(t, 0.0);
    light *= 1.0 - (1.0 - smoothstep(radius - soft, radius + soft, miss)) * step(0.01, radius) * smoothstep(0.1, 0.4, t);
  }
  return light;
}

/// Dims flames as the eye adapts to the dark, which keeps their colour from burning out.
fn flameExposure() -> f32 { return mix(0.35, 1.0, smoothstep(0.0, 0.3, frame.sun.y)) * mix(1.0, 0.1, frame.night); }

/// Radiance per metre of the starboard flame, `p` metres behind the centre of its nozzle.
fn flame(p: vec3f) -> vec3f {
  let radius = aircraft.nozzle.w;
  let along = p.z / (aircraft.volumes[0].high.z - aircraft.volumes[0].low.z);
  if (p.z < 0.0 || along > 1.0) { return vec3f(0.0); }
  // Eddies that ride with the jet and take over towards its tail.
  let eddies = textureSampleLevel(detailTile, linearRepeat, vec3f(p.xy * 0.24, p.z * 0.07 - frame.time * 2.7), 0.0).rg - 0.6;
  let r = length(p.xy) / radius + eddies.x * 1.1 * along;
  // The jet is overexpanded: shocks reflect off its edge and light up a train of diamonds.
  let cell = p.z / (radius * 2.35) + 0.03 * sin(frame.time * 57.0);
  let phase = fract(cell);
  let swell = min(phase / 0.4, (1.0 - phase) / 0.6);
  let diamond = smoothstep(-0.02, 0.24, 0.36 * swell - r) * (0.3 + swell) * exp(-0.42 * floor(cell)) * falloff(0.5, 0.85, along);
  let rim = mix(0.95, 0.6, along) * (0.92 + 0.08 * cos(2.0 * PI * cell));
  let plume = exp(-2.6 * sq(r / rim)) * (1.0 + 2.5 * eddies.y * smoothstep(0.1, 0.5, along));
  let skin = exp(-sq((r - 0.8 * rim) / 0.16)) * falloff(0.05, 0.5, along);
  let sheath = mix(vec3f(0.35, 0.28, 1.0), vec3f(1.0, 0.3, 0.06), smoothstep(0.02, 0.4, along));
  let fire = diamond * mix(vec3f(1.0, 0.62, 0.36), vec3f(1.0, 0.36, 0.08), saturate(along * 3.0)) * 34.0
    + max(plume, 0.0) * sheath * 4.0 + skin * vec3f(0.1, 0.2, 1.0) * 1.8;
  return flameExposure() * aircraft.afterburner * flicker() * sq(1.0 - along) * smoothstep(0.0, 0.2, p.z) * fire;
}

/// Extinction per metre of the vapour above the wings, where fast air cools below its dew point.
fn condensation(p: vec3f) -> f32 {
  let s = abs(p.x);
  let chord = (p.z - 1.067 * s + 3.3) / mix(4.9, 1.0, saturate((s - 2.0) / 3.0));
  let above = (p.y - 0.1) / (0.14 + 0.3 * saturate(chord));
  let extent = smoothstep(0.05, 0.45, chord) * falloff(0.55, 1.15, chord) * smoothstep(0.9, 1.7, s) * falloff(3.2, 4.6, s);
  // The noise streaks past much slower than the air, which would only flicker.
  let drift = vec3f(p.x, p.y * 1.5, p.z * 0.25 - frame.time * 7.0) * 0.2;
  let wisps = textureSampleLevel(detailTile, linearRepeat, drift, 0.0).r;
  return 2.1 * aircraft.vapour * extent * exp(-sq(above)) * smoothstep(0.75, 1.25, wisps + 0.75 * extent);
}

/// Extinction per metre of the cone of vapour that a jet drags along just below the speed of sound:
/// a shell that opens from the canopy to a flat shock behind the wings.
fn vapourCone(p: vec3f) -> f32 {
  let along = (p.z + 1.8) / 5.2;
  if (along < 0.0 || along > 1.0) { return 0.0; }
  let wisps = textureSampleLevel(detailTile, linearRepeat, vec3f(p.xy * 0.16, p.z * 0.06 - frame.time * 3.0), 0.0).rg;
  let depth = 1.3 + 4.7 * sqrt(along) - length(p.xy) - 0.5 * wisps.x;
  let shell = smoothstep(0.0, 0.3, depth) * exp(-max(depth, 0.0) / (0.3 + 1.3 * along * wisps.y));
  return 0.95 * aircraft.cone * shell * (0.3 + along) * smoothstep(0.0, 0.2, along) * falloff(0.9, 1.0, along);
}

/// The cone comes and goes in pulses rather than staying put.
fn pulse() -> f32 { return 0.35 + 0.65 * smoothstep(-0.5, 0.5, sin(frame.time * 3.1) + 0.7 * sin(frame.time * 7.7)); }

/// How readily the air around the aircraft condenses: low over the sea and in clouds.
fn moisture() -> f32 {
  let p = aircraft.parts[0][3].xyz;
  return mix(0.4, 1.0, max(falloff(100.0, 700.0, altitudeAt(p)), saturate(aircraft.cloud * 4.0)));
}

/// The part of a ray within the volume's box, from its entry point on. Empty if x > y.
fn throughBox(box: Box, entry: vec3f, dir: vec3f) -> vec2f {
  let a = (box.low - entry) / dir;
  let b = (box.high - entry) / dir;
  let enter = min(a, b);
  let leave = max(a, b);
  return vec2f(max(max(enter.x, max(enter.y, enter.z)), 0.0), min(leave.x, min(leave.y, leave.z)));
}

/// Glow of both flames along a ray.
fn marchFlames(entry: vec3f, dir: vec3f, offset: f32) -> vec3f {
  let span = throughBox(aircraft.volumes[0], entry, dir);
  let steps = 14;
  var glow = vec3f(0.0);
  for (var side = -1.0; side < 2.0; side += 2.0) {
    // Most of the box is empty, so only the cylinder around the flame is marched.
    let q = entry - aircraft.nozzle.xyz * vec3f(side, 1.0, 1.0);
    let a = max(dot(dir.xy, dir.xy), 1e-6);
    let b = dot(q.xy, dir.xy) / a;
    let disc = b * b - (dot(q.xy, q.xy) - sq(1.45 * aircraft.nozzle.w)) / a;
    if (disc <= 0.0) { continue; }
    let start = max(span.x, -b - sqrt(disc));
    let stride = (min(span.y, -b + sqrt(disc)) - start) / f32(steps);
    if (stride <= 0.0) { continue; }
    for (var i = 0; i < steps; i++) {
      glow += flame(q + dir * (start + stride * (f32(i) + offset))) * stride;
    }
  }
  return glow;
}

/// Optical depth of the vapour along a ray.
fn marchVapour(entry: vec3f, dir: vec3f, offset: f32) -> f32 {
  let steps = 20;
  var depth = 0.0;
  let wings = throughBox(aircraft.volumes[1], entry, dir);
  if (aircraft.vapour > 0.0 && wings.y > wings.x) {
    let stride = (wings.y - wings.x) / f32(steps);
    for (var i = 0; i < steps; i++) {
      depth += condensation(entry + dir * (wings.x + stride * (f32(i) + offset))) * stride;
    }
  }
  let cone = throughBox(aircraft.volumes[2], entry, dir);
  if (aircraft.cone > 0.0 && cone.y > cone.x) {
    let stride = (cone.y - cone.x) / f32(steps);
    let strength = moisture() * pulse();
    for (var i = 0; i < steps; i++) {
      depth += vapourCone(entry + dir * (cone.x + stride * (f32(i) + offset))) * stride * strength;
    }
  }
  return depth;
}

/// Turns directions from world to body space.
fn worldToBody() -> mat3x3f {
  let airframe = aircraft.parts[0];
  return transpose(mat3x3f(airframe[0].xyz, airframe[1].xyz, airframe[2].xyz));
}

/// How deep in a cloud a point is, from 0 to 1.
fn enclosure(density: f32) -> f32 { return 1.0 - exp(-density * EXTINCTION * 15.0); }

/// Light of the clouds behind a pixel.
fn murkBehind(position: vec4f) -> vec3f {
  let clouds = textureSampleLevel(resolvedClouds, linearClamp, position.xy / aircraft.output, 0.0);
  return clouds.rgb / max(1.0 - clouds.a, 0.05);
}

/// Flames and vapour, which fill the boxes drawn for them.
@fragment
fn volumeFragment(in: AircraftVarying) -> @location(0) vec4f {
  let dir = worldToBody() * normalize(in.world);
  let offset = 0.3 + 0.4 * dither(in.position.xy, 0u);
  let fog = 0.25 * enclosure(aircraft.cloud);
  if (in.material == FLAME) { return vec4f(marchFlames(in.body, dir, offset) * (1.0 - fog), 0.0); }
  let depth = marchVapour(in.body, dir, offset);
  let opacity = 1.0 - exp(-depth);
  if (opacity < 0.002) { discard; }
  let white = 0.2 * directLight(frame.altitude) * cloudShadow(in.world) + 0.8 * ambient.sky;
  return vec4f(mix(white, murkBehind(in.position), fog) * opacity, opacity);
}

struct Finish {
  albedo: vec3f,
  roughness: f32,
  metal: f32,
  // Strength of the clear coat on top.
  coat: f32,
}

/// The spinning propeller: three blades smeared by the shutter, which flash where they face the sun.
fn propeller(p: vec3f, sun: vec3f, view: vec3f, daylight: vec3f) -> vec4f {
  let r = length(p.xy) / 1.12;
  let around = vec3f(-p.y, p.x, 0.0) / max(length(p.xy), 1e-3);
  let angle = atan2(p.y, p.x) + aircraft.spin;
  let blades = pow(0.5 + 0.5 * cos(angle * 3.0), 4.0);
  // Blades cover less of a longer circle further out.
  let solid = smoothstep(0.17, 0.3, r) * falloff(0.97, 1.0, r) * mix(0.16, 0.06, r);
  let tip = smoothstep(0.9, 0.93, r);
  let opacity = solid * (0.35 + 3.0 * blades);
  // Twisted: steep at the root and flat at the tip.
  let pitch = atan(0.42 / max(r, 0.1));
  let n = vec3f(0.0, 0.0, -sign(view.z)) * -cos(pitch) + around * sin(pitch);
  let glint = pow(max(dot(n, normalize(sun + view)), 0.0), 90.0);
  let paint = mix(vec3f(0.035), vec3f(0.62, 0.4, 0.05), tip);
  return vec4f(paint * (ambient.sky + ambient.ground + daylight * 0.25) + daylight * glint * 0.7, opacity);
}

@fragment
fn aircraftFragment(in: AircraftVarying) -> @location(0) vec4f {
  let p = in.body;
  let material = in.material;
  let wing = material == WING;
  let fin = material == FIN;
  let smoothNormal = normalize(in.normal);
  // Glints on skin that curves within a pixel would sparkle, so it counts as rougher.
  let bent = min(dot(dpdx(in.normal), dpdx(in.normal)) + dot(dpdy(in.normal), dpdy(in.normal)), 0.3);
  let toBody = worldToBody();
  var n = toBody * smoothNormal;
  // Paint uses derivatives, so it has to come before branching on anything that varies.
  var skin: Livery;
  if (aircraft.jet == 1u) {
    skin = jetLivery(p, in.uv, n.y > 0.0, wing, fin);
  } else {
    skin = propellerLivery(p, in.uv, n.y > 0.0, wing, fin);
  }

  let view = normalize(-in.world);
  let direct = directLight(frame.altitude);
  // Mountains shade it, too, and in an arch little of the sky is left.
  let daylight = direct * cloudShadow(in.world) * terrainShadow(in.world, 0.0, 0.0, 0.5);
  let open = skyAround(in.world);
  // The aircraft parts the clouds, but their mist still streams over it.
  let enclosed = enclosure(sampleCloud(toCloudSpace(in.world), 0u, 4.0).density);
  var fog = 0.0;
  if (enclosed > 0.0) {
    let stream = textureSampleLevel(detailTile, linearRepeat, vec3f(p.xy * 0.2, p.z * 0.012 - frame.time * 1.7), 0.0);
    fog = enclosed * (0.1 + 0.3 * smoothstep(0.4, 1.0, stream.g) * (1.0 - 0.7 * abs(dot(smoothNormal, view))));
  }
  let murk = murkBehind(in.position);
  let sun = toBody * frame.light;
  let v = toBody * view;

  if (material == PROPELLER) {
    let disc = propeller(p, sun, v, daylight);
    return vec4f(mix(disc.rgb, murk, fog) * disc.a, disc.a);
  }

  // Wear: dirt that the wind draws out along the skin, and blotches.
  let smear = textureSampleLevel(detailTile, linearRepeat, vec3f(p.xy * 1.7, p.z * 0.13), 0.0);
  let blotch = textureSampleLevel(detailTile, linearRepeat, p * 0.33, 0.0);
  var finish = Finish(skin.color, 0.5, 0.0, 1.0 - skin.matt);
  let painted = wing || fin || material == BODY;
  var occlusion = in.open.x;
  if (painted) {
    let odd = fract(sin(vec2f(dot(skin.panel, vec2f(12.99, 78.23)), dot(skin.panel, vec2f(39.35, 11.14)))) * 43758.5) - 0.5;
    // Every panel sits a little askew and is not quite flat, which shows in what it mirrors.
    let dents = (blotch.ba - 0.5) * 0.03 + odd * 0.02;
    n = normalize(n + (dents.x * vec3f(0.0, 0.0, 1.0) + dents.y * normalize(cross(n, vec3f(0.0, 0.0, 1.0)) + 1e-4)) * (1.0 - skin.matt));
    var dirt = 0.1 * smoothstep(0.45, 0.8, smear.g) * smoothstep(0.35, 0.65, blotch.r);
    if (aircraft.jet == 0u && !wing) {
      // Soot and oil from the exhausts.
      let behind = p.z + 2.25;
      let spread = 0.07 + 0.05 * behind;
      dirt += 0.75 * exp(-sq((p.y + 0.3 + 0.03 * behind) / spread)) * smoothstep(0.0, 0.1, behind) * exp(-0.6 * max(behind, 0.0)) * (0.35 + smear.r) * step(0.2, abs(p.x));
      dirt += 0.3 * falloff(-0.62, -0.45, p.y) * smoothstep(0.4, 0.75, smear.g) * smoothstep(-2.5, -1.8, p.z);
    }
    if (wing || fin) { dirt += 0.2 * smoothstep(0.76, 0.8, in.uv.x) * smoothstep(0.4, 0.8, smear.r); }
    finish.albedo *= (1.0 + 0.08 * odd.x) * (1.0 - 0.6 * min(skin.seams, 1.0) - 0.35 * skin.rivets);
    finish.albedo = mix(finish.albedo, vec3f(0.045, 0.038, 0.03), min(dirt, 0.9));
    finish.coat *= (1.0 - 0.7 * min(dirt, 1.0)) * (1.0 - 0.6 * min(skin.seams, 1.0));
    // Rain and grit take the gloss off leading edges.
    let worn = falloff(0.0, 0.02, in.uv.x) * f32(wing || fin) * smoothstep(0.5, 0.9, smear.r + 0.4 * blotch.r);
    finish.albedo = mix(finish.albedo, vec3f(0.27, 0.26, 0.24), 0.8 * worn);
    finish.coat *= 1.0 - worn;
    // The gaps in front of control surfaces.
    if ((wing || fin) && abs(n.z) > 0.9 && abs(in.uv.x - 0.6) < 0.25) { occlusion *= 0.15; }
  }
  if (material == METAL) { finish = Finish(vec3f(0.72, 0.71, 0.69), 0.13, 1.0, 0.0); }
  if (material == METAL && aircraft.jet == 0u && p.z > -3.4) { finish = Finish(mix(vec3f(0.3, 0.2, 0.13), vec3f(0.06), smear.r), 0.5, 1.0, 0.0); }
  if (aircraft.jet == 1u && p.z > 4.75 && (material == METAL || material == BODY)) {
    // Bare titanium around the engines, tinted by heat from straw to blue.
    let straw = smoothstep(5.6, 6.2, p.z + 0.4 * (smear.r - 0.5));
    let blue = smoothstep(6.2, 6.9, p.z + 0.4 * (smear.g - 0.5));
    let tint = mix(mix(vec3f(0.42, 0.4, 0.38), vec3f(0.4, 0.27, 0.16), straw), vec3f(0.15, 0.16, 0.25), blue);
    finish = Finish(tint * (0.75 + 0.5 * smear.a), 0.34, 1.0, 0.0);
  }
  if (material == PILOT) {
    // Overalls, and a white helmet with a dark visor.
    let visor = smoothstep(0.02, 0.04, -n.z - 0.62 - 0.6 * abs(n.y - 0.1));
    let helmet = Finish(mix(mix(WHITE, RED, step(abs(n.x), 0.16) * step(0.3, n.y)), vec3f(0.012), visor), 0.35, 0.0, 1.0);
    finish = Finish(vec3f(0.07, 0.085, 0.045) * (0.6 + 0.8 * blotch.r), 0.9, 0.0, 0.0);
    if (p.y > select(0.69, 0.63, aircraft.jet == 1u)) { finish = helmet; }
  }
  let cavity = select(1.0, 0.25, material == INTERIOR || material == EXHAUST);
  if (cavity < 1.0) { finish = Finish(vec3f(select(0.05, 0.14, material == EXHAUST)), 0.7, 0.0, 0.1); }
  var opacity = 1.0;
  if (material == GLASS) {
    finish = Finish(mix(vec3f(0.02, 0.016, 0.01), WHITE, skin.frame), 0.4, 0.0, 1.0);
    opacity = mix(0.22, 1.0, skin.frame);
  } else if (aircraft.wet > 0.01) {
    // Water fills the pores of the paint and runs off in streaks.
    finish.albedo *= 1.0 - 0.3 * aircraft.wet * (1.0 - finish.metal);
    let runs = textureSampleLevel(detailTile, linearRepeat, vec3f(p.xy * 2.3, p.z * 0.4 - frame.time * 0.9), 0.0).ba - 0.5;
    n = normalize(n + vec3f(runs, 0.0) * 0.16 * aircraft.wet);
    finish.coat = mix(finish.coat, 1.6, 0.8 * aircraft.wet * cavity);
  }

  let cosView = max(dot(n, v), 0.1);
  let cosSun = max(dot(n, sun), 0.0);
  let h = normalize(v + sun);
  let cosH = max(dot(n, h), 0.0);
  let away = reflect(-v, n);
  let sunlight = daylight * airframeShadow(p, sun) * cosSun * cavity;

  // Within a cloud, sunlight scattered by the droplets takes the place of sky and sea.
  let glow = direct * 0.05 + ambient.sky * 0.3;
  let up = (transpose(toBody) * n).y;
  let hemisphere = mix(mix(ambient.ground, ambient.sky, up * 0.5 + 0.5) * open, glow, enclosed) * occlusion * cavity;
  // Where the airframe mirrors itself, it is about as bright as this.
  let itself = (sunlight * 0.1 + hemisphere) * 0.4;
  let seen = in.open.y;

  let grazing = schlick(cosView);
  var color = finish.albedo * (1.0 - finish.metal) * (sunlight / PI + hemisphere) * opacity;
  // Bare metal, or the paint under its coat.
  let f0 = mix(vec3f(0.03), finish.albedo, finish.metal);
  let fresnel = f0 + (1.0 - f0) * grazing * sq(1.0 - finish.roughness);
  let mirrored = transpose(toBody) * away;
  color += fresnel * mix(itself, mix(open * environment(mirrored, finish.roughness), glow, enclosed), seen);
  color += sunlight * f0 * ggx(cosH, finish.roughness, bent) / (4.0 * max(cosView, 0.2) + 0.2);
  let gloss = finish.coat * (0.04 + 0.96 * grazing);
  if (gloss > 0.0) {
    color = color * (1.0 - min(gloss, 1.0)) + gloss * mix(itself, mix(open * environment(mirrored, 5.0 * sqrt(bent)), glow, enclosed), seen);
    color += sunlight * finish.coat * 0.04 * ggx(cosH, 0.17, bent) / (4.0 * max(cosView, 0.2) + 0.2);
  }

  // Brighter glints would dot the outline where they fill only a part of a pixel.
  color *= min(1.0, luminance(daylight * 0.45 + ambient.sky * 2.0) / max(luminance(color), 1e-6));

  // The flame lights up the tail.
  let lamp = vec3f(0.8 * sign(p.x), 0.0, 8.0) - p;
  let nearness = max(dot(n, normalize(lamp)), 0.0) / (0.6 + dot(lamp, lamp));
  color += finish.albedo * (1.0 - finish.metal) * aircraft.afterburner * flicker() * HEAT * nearness * mix(9.0, 1.6, frame.night);
  if (material == EXHAUST) {
    // Flame holders: rings joined by spokes, in front of the turbine.
    let q = vec2f(abs(p.x), p.y) - aircraft.nozzle.xy;
    let r = length(q);
    let spokes = smoothstep(0.75, 0.95, cos(atan2(q.y, q.x) * 12.0)) * smoothstep(0.08, 0.12, r);
    let holder = max(spokes, max(exp(-sq((r - 0.17) / 0.018)), exp(-sq((r - 0.32) / 0.018)))) * step(p.z, 4.7);
    color += finish.albedo * holder * hemisphere * 6.0;
    color += aircraft.afterburner * flicker() * flameExposure() * HEAT * mix(0.7, 7.0, sq(falloff(5.0, 6.9, p.z))) * (1.2 - 0.9 * holder);
  }
  if (material == LIGHT) {
    let beacon = select(vec3f(0.1, 1.0, 0.4), vec3f(1.0, 0.08, 0.04), p.x < 0.0);
    color = beacon * mix(mix(2.0, 9.0, falloff(0.0, 0.25, frame.sun.y)), 0.9, frame.night) + frame.night * 5.0 * strobe();
  }
  opacity = max(opacity, min(gloss, 1.0));
  return vec4f(mix(color, murk * opacity, fog), opacity);
}
