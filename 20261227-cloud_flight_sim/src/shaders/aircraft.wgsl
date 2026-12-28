// The aircraft, drawn at output resolution with MSAA over the upscaled scene, so that it stays
// sharp and never ghosts. The material ids are generated from aircraft-mesh.ts.

var<storage, read> ambient: Ambient;
var scene: texture_2d<f32>;
var reflections: texture_2d<f32>;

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
    open += airframeShadow(position + normal * 0.02, side + normal * sqrt(1.0 - out * out), 0.02) / 6.0;
  }
  return AircraftVarying(project(world), world,
    (part * vec4f(normal, 0.0)).xyz, position, surface.xy, u32(surface.z), vec2f(open, airframeShadow(position, mirrored, 0.02)));
}

/// Shift of the background seen through the hot air behind the engines, in screen uv.
fn heatHaze(uv: vec2f) -> vec2f {
  if (aircraft.model != MODEL_JET) { return vec2f(0.0); }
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
  let ripple = detailAt(at, 0.0).ba - 0.5;
  return ripple * heat * (0.35 + 0.65 * aircraft.afterburner) * 0.35 / range;
}

@fragment
fn sceneBackdrop(in: FullscreenVarying) -> @location(0) vec4f {
  let color = sampleSharply(scene, in.uv + heatHaze(in.uv)).rgb;
  return vec4f(max(color, vec3f(0.0)), 1.0);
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

/// Dims flames as the eye adapts to the dark, which keeps their colour from burning out.
fn flameExposure() -> f32 { return mix(0.35, 1.0, smoothstep(0.0, 0.3, frame.sun.y)) * mix(1.0, 0.1, frame.night); }

/// Radiance per metre of the starboard flame, `p` metres behind the centre of its nozzle.
fn flame(p: vec3f) -> vec3f {
  let radius = aircraft.nozzle.w;
  let along = p.z / (aircraft.volumes[0].high.z - aircraft.volumes[0].low.z);
  if (p.z < 0.0 || along > 1.0) { return vec3f(0.0); }
  // Eddies that ride with the jet and take over towards its tail.
  let eddies = detailAt(vec3f(p.xy * 0.24, p.z * 0.07 - frame.time * 2.7), 0.0).rg - 0.6;
  let r = length(p.xy) / radius + eddies.x * 1.1 * along;
  // The jet is overexpanded: shocks reflect off its edge and light up a train of diamonds.
  let cell = p.z / (radius * 2.35) + 0.03 * sin(frame.time * 57.0);
  let phase = fract(cell);
  let bulge = min(phase / 0.4, (1.0 - phase) / 0.6);
  let diamond = smoothstep(-0.02, 0.24, 0.36 * bulge - r) * (0.3 + bulge) * exp(-0.42 * floor(cell)) * falloff(0.5, 0.85, along);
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
  let wisps = detailAt(drift, 0.0).r;
  return 2.1 * aircraft.vapour * extent * exp(-sq(above)) * smoothstep(0.75, 1.25, wisps + 0.75 * extent);
}

/// Extinction per metre of the cone of vapour that a jet drags along just below the speed of sound:
/// a shell that opens from the canopy to a flat shock behind the wings.
fn vapourCone(p: vec3f) -> f32 {
  let along = (p.z + 1.8) / 5.2;
  if (along < 0.0 || along > 1.0) { return 0.0; }
  let wisps = detailAt(vec3f(p.xy * 0.16, p.z * 0.06 - frame.time * 3.0), 0.0).rg;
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

/// The spinning propeller: blades smeared by the shutter, which flash where they face the sun.
fn propeller(p: vec3f, sun: vec3f, view: vec3f, daylight: vec3f) -> vec4f {
  let hub = aircraft.propellers[select(0u, 1u, distance(p, aircraft.propellers[1].xyz) < aircraft.propellers[1].w + 0.1)];
  let q = p.xy - hub.xy;
  let r = length(q) / hub.w;
  let around = vec3f(-q.y, q.x, 0.0) / max(length(q), 1e-3);
  let angle = atan2(q.y, q.x) + aircraft.spin;
  let blades = pow(0.5 + 0.5 * cos(angle * aircraft.blades), 4.0);
  // Blades cover less of a longer circle further out.
  let solid = smoothstep(0.17, 0.3, r) * falloff(0.97, 1.0, r) * mix(0.16, 0.06, r);
  let tip = smoothstep(0.9, 0.93, r);
  // The broad black blades of the water bomber have pale tips.
  let broad = f32(aircraft.model == MODEL_SCOOPER);
  let opacity = solid * (0.35 + 3.0 * blades) * (1.0 + broad);
  // Twisted: steep at the root and flat at the tip.
  let pitch = atan(0.42 / max(r, 0.1));
  let n = vec3f(0.0, 0.0, -sign(view.z)) * -cos(pitch) + around * sin(pitch);
  let glint = pow(max(dot(n, normalize(sun + view)), 0.0), 90.0);
  let paint = mix(vec3f(0.035 - 0.025 * broad), mix(vec3f(0.62, 0.4, 0.05), WHITE * 0.7, broad), tip);
  return vec4f(paint * (ambient.sky + ambient.ground + daylight * 0.25) + daylight * glint * 0.7, opacity);
}

/// Metres of water that a view ray passes before it reaches a point of the aircraft, negative by how high the
/// point is above the sea.
fn waterBefore(p: vec3f, view: vec3f) -> f32 {
  let height = altitudeAt(p);
  if (height > 6.0) { return -height; }
  let depth = seaLevel(p) - height;
  var path = depth / max(view.y, 0.2);
  // Crests that are nearer may hide it.
  for (var i = 0; i < 4; i++) {
    let q = p + view * vec4f(1.5, 4.0, 9.0, 18.0)[i];
    if (altitudeAt(q) > 5.0) { break; }
    path = max(path, 4.0 * (seaLevel(q) - altitudeAt(q)));
  }
  return path;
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
  switch aircraft.model {
    case MODEL_JET: { skin = jetLivery(p, in.uv, n.y > 0.0, wing, fin); }
    case MODEL_SEAPLANE: { skin = seaplaneLivery(p, in.uv, n.y > 0.0, wing, fin); }
    case MODEL_SCOOPER: { skin = scooperLivery(p, in.uv, n.y > 0.0, wing, fin); }
    default: { skin = propellerLivery(p, in.uv, n.y > 0.0, wing, fin); }
  }

  let view = normalize(-in.world);
  let under = waterBefore(in.world, view);
  // Of what lies below the water there is no image in it.
  if (frame.altitude < 0.0 && under > 0.0) { discard; }
  let direct = directLight(frame.altitude);
  // Mountains shade it, too, and in an arch little of the sky is left.
  let daylight = direct * cloudShadow(in.world) * terrainShadow(in.world, 0.0, 0.0, 0.5);
  let open = skyAround(in.world);
  // The aircraft parts the clouds, but their mist still streams over it.
  let enclosed = enclosure(sampleCloud(toCloudSpace(in.world), 0u, 4.0).density);
  var fog = 0.0;
  if (enclosed > 0.0) {
    let stream = detailAt(vec3f(p.xy * 0.2, p.z * 0.012 - frame.time * 1.7), 0.0);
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
  let smear = detailAt(vec3f(p.xy * 1.7, p.z * 0.13), 0.0);
  let blotch = detailAt(p * 0.33, 0.0);
  var finish = Finish(skin.color, 0.5, 0.0, 1.0 - skin.matt);
  let painted = wing || fin || material == BODY;
  // Samples at the outline may lie beside their triangle, where it goes on far beyond 0 and 1.
  let share = saturate(in.open);
  var occlusion = share.x;
  if (painted) {
    let odd = fract(sin(vec2f(dot(skin.panel, vec2f(12.99, 78.23)), dot(skin.panel, vec2f(39.35, 11.14)))) * 43758.5) - 0.5;
    // Every panel sits a little askew and is not quite flat, which shows in what it mirrors.
    let dents = (blotch.ba - 0.5) * 0.03 + odd * 0.02;
    n = normalize(n + (dents.x * vec3f(0.0, 0.0, 1.0) + dents.y * normalize(cross(n, vec3f(0.0, 0.0, 1.0)) + 1e-4)) * (1.0 - skin.matt));
    var dirt = 0.1 * smoothstep(0.45, 0.8, smear.g) * smoothstep(0.35, 0.65, blotch.r);
    if (aircraft.model == MODEL_PROPELLER && !wing) {
      // Soot and oil from the exhausts.
      let behind = p.z + 2.25;
      let spread = 0.07 + 0.05 * behind;
      dirt += 0.75 * exp(-sq((p.y + 0.3 + 0.03 * behind) / spread)) * smoothstep(0.0, 0.1, behind) * exp(-0.6 * max(behind, 0.0)) * (0.35 + smear.r) * step(0.2, abs(p.x));
      dirt += 0.3 * falloff(-0.62, -0.45, p.y) * smoothstep(0.4, 0.75, smear.g) * smoothstep(-2.5, -1.8, p.z);
    }
    if (wing || fin) { dirt += 0.2 * smoothstep(0.76, 0.8, in.uv.x) * smoothstep(0.4, 0.8, smear.r); }
    // A moulded skin stays clean.
    let care = select(1.0, 0.25, aircraft.model == MODEL_SEAPLANE);
    dirt *= care;
    finish.albedo *= (1.0 + 0.08 * odd.x) * (1.0 - 0.6 * min(skin.seams, 1.0) - 0.35 * skin.rivets);
    finish.albedo = mix(finish.albedo, vec3f(0.045, 0.038, 0.03), min(dirt, 0.9));
    finish.coat *= (1.0 - 0.7 * min(dirt, 1.0)) * (1.0 - 0.6 * min(skin.seams, 1.0));
    // Rain and grit take the gloss off leading edges.
    let edge = select(0.02, 0.002, aircraft.model == MODEL_SCOOPER);
    let worn = step(1.0, care) * falloff(0.0, edge, in.uv.x) * f32(wing || fin) * smoothstep(0.5, 0.9, smear.r + 0.4 * blotch.r);
    finish.albedo = mix(finish.albedo, vec3f(0.27, 0.26, 0.24), 0.8 * worn);
    finish.coat *= 1.0 - worn;
    // The gaps in front of control surfaces.
    if ((wing || fin) && abs(n.z) > 0.9 && abs(in.uv.x - 0.6) < 0.25) { occlusion *= 0.15; }
  }
  if (material == METAL) { finish = Finish(vec3f(0.72, 0.71, 0.69), 0.13, 1.0, 0.0); }
  if (material == METAL && aircraft.model == MODEL_PROPELLER && p.z > -3.4) { finish = Finish(mix(vec3f(0.3, 0.2, 0.13), vec3f(0.06), smear.r), 0.5, 1.0, 0.0); }
  if (aircraft.model == MODEL_JET && p.z > 4.75 && (material == METAL || material == BODY)) {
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
    if (p.y > select(0.69, 0.63, aircraft.model == MODEL_JET)) { finish = helmet; }
  }
  let cavity = select(1.0, 0.25, material == INTERIOR || material == EXHAUST);
  if (cavity < 1.0) { finish = Finish(vec3f(select(0.05, 0.14, material == EXHAUST)), 0.7, 0.0, 0.1); }
  if (aircraft.model == MODEL_SEAPLANE) { finish = seaplaneFinish(finish, material, p, n); }
  if (aircraft.model == MODEL_SCOOPER) { finish = scooperFinish(finish, material, p, n); }
  var opacity = 1.0;
  if (material == GLASS) {
    let painted = aircraft.model == MODEL_SEAPLANE || aircraft.model == MODEL_SCOOPER;
    finish = Finish(mix(vec3f(0.02, 0.016, 0.01), select(WHITE, skin.color, painted), skin.frame), 0.4, 0.0, 1.0);
    opacity = mix(select(0.22, 0.36, aircraft.model == MODEL_SEAPLANE), 1.0, skin.frame);
  } else if (aircraft.wet > 0.01) {
    // Water fills the pores of the paint and runs off in streaks.
    finish.albedo *= 1.0 - 0.3 * aircraft.wet * (1.0 - finish.metal);
    let runs = detailAt(vec3f(p.xy * 2.3, p.z * 0.4 - frame.time * 0.9), 0.0).ba - 0.5;
    n = normalize(n + vec3f(runs, 0.0) * 0.16 * aircraft.wet);
    finish.coat = mix(finish.coat, 1.6, 0.8 * aircraft.wet * cavity);
  }
  // The sea leaves the hull dark and glossy up to a ragged line, below which it runs off in rivulets.
  let line = p.y - aircraft.hull.y - 0.22 - 0.5 * smear.r - 0.25 * blotch.g;
  let soaked = aircraft.soaked * falloff(-0.25, 0.03, line * mix(2.5, 1.0, aircraft.soaked)) * f32(aircraft.hull.z > 0.0 && painted);
  finish.albedo *= 1.0 - 0.2 * soaked;
  finish.coat = mix(finish.coat, 0.6, soaked);
  finish.roughness = mix(finish.roughness, 0.4, soaked);

  let cosView = max(dot(n, v), 0.1);
  let cosSun = max(dot(n, sun), 0.0);
  let h = normalize(v + sun);
  let cosH = max(dot(n, h), 0.0);
  let away = reflect(-v, n);
  let sunlight = daylight * airframeShadow(p, sun, 0.02) * cosSun * cavity;

  // Within a cloud, sunlight scattered by the droplets takes the place of sky and sea.
  let glow = direct * 0.05 + ambient.sky * 0.3;
  let up = (transpose(toBody) * n).y;
  let hemisphere = mix(mix(ambient.ground, ambient.sky, up * 0.5 + 0.5) * open, glow, enclosed) * occlusion * cavity;
  // Where the airframe mirrors itself, it is about as bright as this.
  let itself = (sunlight * 0.1 + hemisphere) * 0.4;
  let seen = share.y;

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
    let beacon = select(select(vec3f(0.1, 1.0, 0.4), vec3f(1.0, 0.08, 0.04), p.x < 0.0), vec3f(1.0, 0.9, 0.7), abs(p.x) < 1.0);
    color = beacon * mix(mix(2.0, 9.0, falloff(0.0, 0.25, frame.sun.y)), 0.9, frame.night) + frame.night * 5.0 * strobe();
  }
  if (aircraft.model == MODEL_SEAPLANE && material == PILOT) {
    // The glow of the instruments.
    color += frame.night * vec3f(0.3, 0.8, 1.0) * 0.045 * finish.albedo * falloff(-1.5, -0.8, p.z);
  }
  if (aircraft.model == MODEL_SCOOPER) { color = max(color, vec3f(0.0)) + scooperLamps(max(finish.albedo, vec3f(0.0)), material, p); }
  opacity = max(opacity, min(gloss, 1.0));
  if (under > -0.3) {
    // Foam laps at the hull.
    let lap = 0.03 + 0.2 * smoothstep(0.45, 0.8, smear.r) * smoothstep(0.0, 15.0, trail[0].speed);
    // Narrower than a pixel, it would be a dotted line.
    let pixel = 2.0 * length(in.world) * frame.pixelAngle;
    let foam = falloff(0.0, 0.05 + pixel, abs(under + 0.6 * lap) - lap) * lap / (lap + pixel);
    color = mix(color, (daylight * max(frame.light.y, 0.2) / PI + ambient.sky) * 0.6, 0.75 * foam);
    if (under > 0.0) {
      let seen = exp(-under * vec3f(3.5, 1.9, 1.6)) * (1.0 - WATER_F0 - schlick(max(view.y, 0.0)));
      let sea = textureSampleLevel(scene, linearClamp, in.position.xy / aircraft.output, 0.0).rgb;
      return vec4f(mix(sea, color, seen * opacity), 1.0);
    }
  }
  return vec4f(mix(color, murk * opacity, fog), opacity);
}
