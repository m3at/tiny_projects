// Land and sea. Lengths in kilometres.

/// In rgb the square root of the reflectance, in a the share of land; then slopes, lamps and how cool they are.
var groundMap: texture_2d_array<f32>;
var reliefMap: texture_2d_array<f32>;
var mapSampler: sampler;

struct Ground {
  albedo: vec3f,
  land: f32,
  // Rise towards the east and the north.
  slope: vec2f,
  // On water, how strong the wind is, and how much of a slick there is.
  wind: vec2f,
  lamps: f32,
  cool: f32,
}

fn ground01(land: f32) -> f32 { return smoothstep(0.3, 0.6, land); }

/// Reefs, lagoons, beaches and palms from nearby, where the map only knows their outlines: reflectance, and the share of
/// land. `mapped` is what it has for them, and `inland` rises from 0 to 1 across the shore.
fn atollAt(q: vec2f, mapped: vec3f, inland: f32, footprint: f32) -> vec4f {
  let a = textureSampleLevel(shapeNoise, linearRepeat, vec3f(q, 0.9) / 2.9, log2(max(footprint * 44.0, 1.0)));
  let b = textureSampleLevel(detailNoise, linearRepeat, vec3f(q, 0.2) / 0.61, log2(max(footprint * 210.0, 1.0)));
  let c = textureSampleLevel(detailNoise, linearRepeat, vec3f(q.yx, 0.03) / 0.083, log2(max(footprint * 1540.0, 1.0)));
  let frayed = 0.22 * (a.g - 0.5) + 0.4 * (b.b - 0.5) + 0.16 * (c.r - 0.55);
  // From 0, the deep sea, by 0.4, a lagoon, to 1, where sand and coral nearly dry.
  let known = saturate(log(max(mapped.g, 0.004) / 0.0068) / 4.07);
  let shallow = known + frayed * smoothstep(0.05, 0.5, known);
  var sea = mapped;
  if (known > 0.05) {
    sea = mix(vec3f(0.003, 0.03, 0.056), vec3f(0.008, 0.095, 0.13), smoothstep(0.4, 0.55, shallow));
    sea = mix(sea, vec3f(0.045, 0.24, 0.25), smoothstep(0.52, 0.72, shallow));
    sea = mix(sea, vec3f(0.27, 0.42, 0.35), smoothstep(0.74, 0.96, shallow));
    // Coral in heads and banks, brown and olive.
    let coral = smoothstep(0.45, 0.68, b.g * 0.5 + c.r * 0.5) * smoothstep(0.5, 0.64, shallow) * smoothstep(1.05, 0.85, shallow);
    sea = mix(sea, vec3f(0.045, 0.085, 0.06), 0.8 * coral);
    sea = mix(mapped, sea, smoothstep(0.04, 0.2, known));
  }
  // The rims carry strings of small islands.
  let islet = smoothstep(0.86, 0.96, known) * smoothstep(0.52, 0.64, a.g + 0.35 * (b.b - 0.5));
  let shore = max(inland, 0.68 * islet) + 0.5 * frayed;
  let land = smoothstep(0.44, 0.5, shore);
  let sand = vec3f(0.56, 0.5, 0.39) * (0.85 + 0.3 * c.r);
  let palms = mix(vec3f(0.012, 0.026, 0.008), vec3f(0.05, 0.078, 0.022), smoothstep(0.3, 0.75, 0.55 * c.r + 0.3 * b.r + 0.15 * a.g));
  return vec4f(mix(sea, mix(sand, palms, smoothstep(0.55, 0.64, shore)), land), land);
}

/// The ground at a place, for a pixel that covers `across` along the first and `along` across the second axis.
fn groundAt(q: vec2f, across: vec2f, along: vec2f, noise: f32) -> Ground {
  var layer = LAYERS_COUNT - 1;
  for (; layer > 0; layer--) {
    let o = abs(q - LAYERS[layer].xy) / LAYERS[layer].z;
    if (max(o.x, o.y) < 0.99 - 0.08 * noise) { break; }
  }
  let l = LAYERS[layer];
  let texel = 2.0 * l.z / f32(textureDimensions(groundMap).x);
  let footprint = length(across);
  var at = q;
  // Below the size of a texel, coasts wander at random.
  let missing = smoothstep(1.0, 0.25, footprint / texel);
  if (missing > 0.0) {
    let a = textureSampleLevel(shapeNoise, linearRepeat, vec3f(q, 0.4) / (texel * 24.0), 0.0);
    let b = textureSampleLevel(shapeNoise, linearRepeat, vec3f(q.yx, 0.7) / (texel * 5.0), 0.0);
    at += missing * texel * (1.6 * (a.gr - vec2f(0.5, 0.6)) + 0.6 * (b.gr - vec2f(0.5, 0.6)));
  }
  let scale = vec2f(1.0, -1.0) / (2.0 * l.z);
  let uv = (at - l.xy) * scale + 0.5;
  let g = textureSampleGrad(groundMap, mapSampler, uv, layer, across * scale, along * scale);
  // The finest maps show nothing but sea and atolls, for which that of a coarser one will do.
  let high = select(layer, 1, layer >= RELIEF_LAYERS);
  let wide = vec2f(1.0, -1.0) / (2.0 * LAYERS[high].z);
  var r = textureSampleGrad(reliefMap, mapSampler, (q - LAYERS[high].xy) * wide + 0.5, high, across * wide, along * wide);
  if (high != layer) { r = vec4f(mix(r.rg, vec2f(0.5), ground01(g.a)), r.ba); }
  let v = (r.rg - 0.5) / 0.6;
  var ground = Ground(g.rgb * g.rgb, g.a, v / (1.02 - min(abs(v), vec2f(1.0))), r.rg, exp2(r.b * 12.0) - 1.0, r.a);
  if (missing > 0.0 && layer == LAYERS_COUNT - 1) {
    let near = atollAt(q, ground.albedo, g.a, footprint);
    ground.albedo = mix(ground.albedo, near.rgb, missing);
    ground.land = mix(ground.land, near.a, missing);
  } else if (missing > 0.0) {
    ground.land = mix(ground.land, smoothstep(0.42, 0.58, ground.land), missing);
    let grain = textureSampleLevel(shapeNoise, linearRepeat, vec3f(q, 0.1) / (texel * 9.0), log2(max(footprint / texel * 14.0, 1.0)));
    ground.albedo *= mix(1.0, 0.55 + 0.9 * grain.g, missing * ground.land);
  }
  return ground;
}

/// Coconut palms, in kilometres.
const PALMS = 0.016;

/// The same from low above an atoll, where palms hide what is behind them: the crowns or trunks that the ray meets first.
fn groundBehindPalms(q: vec2f, across: vec2f, along: vec2f, toEye: vec3f, noise: f32) -> Ground {
  let ground = groundAt(q, across, along, noise);
  let l = LAYERS[LAYERS_COUNT - 1];
  let uv = (q - l.xy) * vec2f(1.0, -1.0) / (2.0 * l.z) + 0.5;
  // Not over the open sea.
  if (textureSampleLevel(groundMap, linearClamp, uv, LAYERS_COUNT - 1, 3.0).g < 0.13) { return ground; }
  for (var i = 0; i < 5; i++) {
    let height = 1.0 - (f32(i) + noise) / 5.0;
    let at = q + toEye.xz / max(toEye.y, 0.015) * PALMS * height;
    // Crowns of all heights, thinner towards the beach.
    let crowns = textureSampleLevel(detailNoise, linearRepeat, vec3f(at, 0.6) / 0.071, noiseLevel(0.071, 0.5 * length(across)));
    let stand = textureSampleLevel(shapeNoise, linearRepeat, vec3f(at, 0.3) / 0.9, 0.0).g;
    if (height > 1.5 * crowns.r + 0.9 * (stand - 0.5) - 0.12) { continue; }
    let there = groundAt(at, across, along, noise);
    if (there.land > 0.5 && there.albedo.r < 0.09) {
      var palms = there;
      palms.albedo *= mix(0.25, 1.35, height * height) * (0.55 + 0.8 * crowns.r);
      return palms;
    }
  }
  return ground;
}

/// Wind over the sea in m/s, which decides how the glitter spreads. The map has it in patches; here are gusts and cat's
/// paws, and slicks that currents draw out into threads.
fn windAt(q: vec2f, blur: f32, mapped: vec2f) -> f32 {
  let turned = vec2f(0.83 * q.x - 0.56 * q.y, 0.56 * q.x + 0.83 * q.y);
  let eddy = textureSampleLevel(shapeNoise, linearRepeat, vec3f(q * vec2f(1.0, 1.3), 7.0) / 171.0, noiseLevel(171.0, blur));
  let swirled = q + (eddy.ga - 0.5) * 17.0;
  let gusts = textureSampleLevel(shapeNoise, linearRepeat, vec3f(swirled * vec2f(0.6, 1.5), 3.0) / 67.0, noiseLevel(67.0, blur));
  let paws = textureSampleLevel(shapeNoise, linearRepeat, vec3f(turned * vec2f(1.0, 1.7), 2.0) / 19.0, noiseLevel(19.0, blur));
  let threads = textureSampleLevel(shapeNoise, linearRepeat, vec3f(swirled * vec2f(0.55, 1.2), 6.0) / 83.0, noiseLevel(83.0, blur));
  let seen = smoothstep(4.0, 0.8, blur);
  let slick = seen * smoothstep(0.7, 1.0, 1.0 - 2.6 * abs(threads.g - 0.5)) * smoothstep(0.45, 0.7, eddy.g);
  let ruffled = 1.0 + seen * (1.1 * (gusts.g - 0.5) + 0.8 * smoothstep(1.6, 0.4, blur) * (paws.g - 0.5));
  return max(mix(1.6, 9.5, smoothstep(0.2, 0.8, mapped.x)) * mix(1.12, 0.78, mapped.y) * max(ruffled, 0.3) * (1.0 - 0.45 * slick), 0.8);
}

/// Variance of the slopes of waves for a wind in m/s (Cox and Munk).
fn waveVariance(wind: f32) -> f32 { return 0.003 + 0.00512 * wind; }

/// Radiance of a light mirrored by waves too small to see, per unit of its illuminance. `normal` is that of the
/// waves that show, and `variance` that of the slopes of the others along `heading` and across.
fn glitter(view: vec3f, light: vec3f, normal: vec3f, heading: vec3f, variance: vec2f) -> f32 {
  let h = normalize(view + light);
  let c = max(dot(h, normal), 1e-3);
  let slope = h / c - normal;
  let along = dot(slope, heading);
  let across = dot(slope, slope) - along * along;
  let x = 0.5 * (along * along / variance.x + max(across, 0.0) / variance.y);
  // Steep facets are rarer than chance has it, and those that lie nearly flat more common.
  let share = (0.62 * exp(-x) + 0.38 * 4.5 * exp(-4.5 * x)) / (2.0 * PI * sqrt(variance.x * variance.y));
  let mirrored = 0.02 + 0.98 * schlick(dot(view, h));
  // Grazing light meets the fronts of waves.
  let facing = max(dot(view, normal), 0.0) + 0.5 * sqrt(variance.x);
  return mirrored * share / (4.0 * sq(sq(c)) * facing);
}

/// The clear sky as the sea mirrors it, not far from the anchor.
fn skyAbove(dir: vec3f) -> vec3f {
  let r = EARTH_KM;
  let b = r * max(dir.y, 0.0);
  let end = -b + sqrt(b * b + AIR_KM * (2.0 * r + AIR_KM));
  var light = vec3f(0.0);
  var through = vec3f(1.0);
  let steps = 6;
  for (var i = 0; i < steps; i++) {
    let near = end * sq(f32(i) / f32(steps));
    let far = end * sq(f32(i + 1) / f32(steps));
    let t = 0.5 * (near + far);
    let height = (t * t + 2.0 * b * t) / (r + sqrt(r * r + t * t + 2.0 * b * t));
    let m = mediumAt(height);
    let passed = exp(-m.extinction * (far - near));
    light += through * airSource(m, height, dir, t, 1.0) * (1.0 - passed) / m.extinction;
    through *= passed;
  }
  return light;
}

/// Lamps by night, broken up into blocks and streets where the map has no room for them.
fn lampLight(q: vec2f, blur: f32, lamps: f32, cool: f32) -> vec3f {
  let blocks = textureSampleLevel(shapeNoise, linearRepeat, vec3f(q, 1.7) / 16.0, noiseLevel(16.0, blur));
  let streets = textureSampleLevel(detailNoise, linearRepeat, vec3f(q.yx, 0.3) / 9.0, noiseLevel(9.0, blur));
  let pattern = mix(sq(blocks.b * 1.2) * 0.5 + sq(streets.r) * 1.4, 0.8, smoothstep(0.6, 4.0, blur));
  let tint = mix(mix(vec3f(1.35, 0.72, 0.26), vec3f(0.86, 0.95, 1.15), min(cool / 0.6, 1.0)), vec3f(0.3, 1.25, 0.75), smoothstep(0.62, 0.95, cool));
  return lamps * 2.6e-6 * pattern * tint;
}

/// Share of the sunlight that clouds left to the place that `surfaceLight` looked at last, for the air above it.
var<private> sunlit: f32 = 1.0;

/// Radiance of land and sea at a point of the sphere.
fn surfaceLight(dir: vec3f, distance: f32, noise: f32) -> vec3f {
  let p = zenithPoint(dir, distance);
  let n = normalize(p + vec3f(0.0, EARTH_KM, 0.0));
  let q = planeAt(p);
  let cosine = max(-dot(dir, n), 0.0);
  let footprint = distance * frame.pixelAngle;
  let toEye = localDirection(n, -dir);
  let heading = normalize(toEye.xz + vec2f(1e-6, 0.0));
  let along = heading * footprint / max(cosine, 0.05);
  let across = vec2f(-heading.y, heading.x) * footprint;
  var ground: Ground;
  if (distance < 9.0 && frame.panorama < 0.5) {
    ground = groundBehindPalms(q, across, along, toEye, noise);
  } else {
    ground = groundAt(q, across, along, noise);
  }

  let toSun = localDirection(n, frame.sun);
  let toMoon = localDirection(n, frame.moon);
  let sunCosine = toSun.y;
  let blur = footprint / max(cosine, 0.3);
  var sun = frame.sunlight * lightThrough(0.0, sunCosine);
  let pictured = planetShare(sunCosine);
  let share = fleeceShare(distance, sunCosine) * (1.0 - pictured);
  // From above the air, just after sunrise.
  let dawn = share * lowOrbit() * smoothstep(0.13, 0.05, sunCosine);
  // Their tops see the sun some minutes before the sea does.
  let aloft = lightThrough(FLEECE_KM, sunCosine + 0.035 * dawn) * frame.sunlight;
  var beside = 1.0;
  if (sun.r > 0.0) {
    if (pictured < 1.0) { beside = cloudShade(q, toSun, blur, share, noise); }
    if (pictured > 0.0) { beside = mix(beside, planetShade(q, toSun, blur), pictured); }
  }
  sun *= beside;
  var fleece = Fleece(0.0, 0.0, 0.0);
  if (share > 0.0) {
    // Many small ones stand over the sea at sunrise, before the day gathers them.
    let cover = share * fleeceCover(q, blur) * (1.0 + 0.9 * dawn);
    fleece = fleeceAt(q, cover, dawn, blur);
    // What stands between here and the sun is some kilometres away.
    let away = toSun.xz / max(toSun.y, mix(0.12, 0.05, dawn)) * FLEECE_KM;
    let shade = fleeceShade(q, fleeceAt(q + away, cover, dawn, blur), away, blur) * veilShade(q, toSun, blur);
    sun *= shade;
    beside *= shade;
  }
  let sky = frame.sunlight * skyLight(0.0, sunCosine) + frame.moonlight * MOON_TINT * skyLight(0.0, toMoon.y) + vec3f(0.6, 0.8, 1.2) * 3e-10 * frame.sunlight;
  let night = smoothstep(0.02, -0.06, sunCosine);
  var moon = vec3f(0.0);
  if (night > 0.0 && toMoon.y > 0.0) { moon = frame.moonlight * MOON_TINT * lightThrough(0.0, toMoon.y) * cloudShade(q, toMoon, blur, 0.0, noise); }

  // Land: matt, and shaded by its relief.
  let tilt = normalize(vec3f(-ground.slope.x, 1.0, -ground.slope.y));
  let facing = max(dot(tilt, toSun), 0.0) * smoothstep(-0.02, 0.05, sunCosine);
  // By night, eyes and film see hardly any colour.
  let grey = mix(ground.albedo, vec3f(luminance(ground.albedo)), 0.7 * night) * mix(vec3f(1.0), vec3f(0.7, 0.8, 0.95), pictured * (1.0 - ground.land));
  let land = grey / PI * (sun * facing + sky + moon * max(dot(tilt, toMoon), 0.0));

  // Sea: light from within, the mirrored sky, and the glitter of the sun.
  let variance = waveVariance(windAt(q, blur, ground.wind));
  let ahead = normalize(dir - n * dot(dir, n) + vec3f(1e-6, 0.0, 0.0));
  var normal = n;
  var hidden = vec2f(1.0);
  var crest = 0.0;
  if (distance < 60.0) {
    // Single waves, in metres.
    let size = footprint * 1000.0;
    let side = vec2f(-ahead.z, ahead.x) * size;
    let depth = ahead.xz * size / max(cosine, 0.03);
    let w = wavesAt(dir.xz * distance * 1000.0, side, depth);
    let calm = mix(0.6, 1.15, ground.wind.x);
    normal = normalize(n - vec3f(w.slope.x, 0.0, w.slope.y) * calm);
    hidden = vec2f(hiddenWaves(length(depth)), hiddenWaves(size));
    crest = w.height;
  }
  let view = -dir;
  let turnedAway = dot(view, normal);
  if (turnedAway < 0.02) { normal = normalize(normal + view * (0.02 - turnedAway)); }
  let spread = 0.5 * variance * hidden + 1e-5;
  let rough = sqrt(spread.x + spread.y);
  let grazing = clamp(dot(view, normal), 0.02, 1.0);
  let mirrored = 0.02 + 0.98 * pow(1.0 - grazing, 5.0 * exp(-2.69 * rough)) / (1.0 + 22.7 * pow(rough, 1.5));
  var bounce = reflect(dir, normal);
  bounce = normalize(bounce + n * (abs(dot(bounce, n)) - dot(bounce, n) + 0.35 * rough));
  var above = sky / PI;
  if (frame.altitude < 9000.0 && frame.panorama < 0.5) {
    // With its clouds. The small panorama itself does without, or light would go around in circles.
    // Not from below its horizon, which is several degrees wide in there.
    let lifted = normalize(bounce + n * max(0.1 - dot(bounce, n), 0.0));
    above = environment(lifted, 0.02 + rough);
  } else if (distance < 60.0 + 60.0 * noise) {
    above = skyAbove(bounce);
  }
  let inside = grey * (1.0 + 0.5 * clamp(crest, -0.8, 1.6));
  var water = inside / PI * (sun * max(sunCosine, 0.0) + sky + moon * max(toMoon.y, 0.0)) * (1.0 - mirrored) + mirrored * above;
  if (sunCosine > -0.03) {
    // Seen from high up, the glitter is made of countless flashes, no two pixels of which have the same number.
    let grain = hash31(vec3f(floor(q / max(footprint, 0.002) * 0.7), floor(frame.time * 7.0)));
    let sparkle = mix(1.0, 0.55 + 0.45 * -log(max(grain, 0.004)), smoothstep(20.0, 80.0, distance) * falloff(0.5, 1.6, footprint));
    water += sun * sparkle * glitter(view, frame.sun, normal, ahead, spread);
  }
  if (dawn > 0.0) {
    // The horizon there is far brighter than the mean of the sky, and the wind draws it out over the sea in streaks.
    let towards = saturate(0.5 + 0.5 * dot(normalize(bounce - n * dot(bounce, n) + vec3f(1e-6, 0.0, 0.0)), normalize(frame.sun - n * sunCosine + vec3f(1e-6, 0.0, 0.0))));
    water += dawn * 5.0 * sq(sq(towards)) * mirrored * sky / PI * vec3f(1.7, 0.95, 0.6) * smoothstep(0.004, 0.045, variance);
  }
  if (night > 0.0) { water += moon * glitter(view, frame.moon, normal, ahead, spread); }

  var light = mix(water, land, ground.land);
  if (share > 0.0) {
    let heaps = fleeceLight(q, fleece, toSun, aloft, sky, dawn, blur);
    light = mix(light, heaps.rgb, heaps.a);
    // Not for a sun that is so low that shadows never end.
    sunlit = mix(1.0, beside, (1.0 - heaps.a) * smoothstep(mix(0.07, 0.01, dawn), mix(0.14, 0.06, dawn), sunCosine));
  }
  if (night > 0.0) { light += night * lampLight(q, blur, ground.lamps, ground.cool); }
  return light;
}
