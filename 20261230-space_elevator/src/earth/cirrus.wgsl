// Ice clouds: one thin sheet, combed into fibres by the wind. Lengths in kilometres.

const CIRRUS_KM = 11.8;

/// The last light of the sun is red, but as film has it, never quite pure.
fn softRed(light: vec3f) -> vec3f {
  let share = f32(frame.altitude < 1e6);
  return max(light, light.r * vec3f(1.0, 0.24, 0.13) * share);
}

/// A coarse level of the noise, without the steps that a sampler makes, whose weights have but
/// eight bits. They would show where it displaces something by many kilometres.
fn broadNoise(p: vec3f, level: i32) -> vec4f {
  let size = 128 >> u32(level);
  let at = p * f32(size) - 0.5;
  let cell = vec3i(floor(at));
  let f = at - floor(at);
  var sum = vec4f(0.0);
  for (var i = 0; i < 8; i++) {
    let o = vec3i(i & 1, (i >> 1u) & 1, i >> 2u);
    let w = mix(1.0 - f, f, vec3f(o));
    sum += w.x * w.y * w.z * textureLoad(shapeNoise, (cell + o) & vec3i(size - 1), level);
  }
  return sum;
}

/// How much ice a fibre has, given the ridges of a noise, or the mean of that where they are too fine to show.
fn fibre(ridge: f32, share: f32) -> f32 { return mix(0.3, sq(sq(ridge)), share); }

/// Ice combed into fibres: its optical depth, and how the sun models it.
fn fibresAt(q: vec2f, w: vec4f, towards: vec2f, footprint: f32) -> vec2f {
  // Fibres along the wind, which wanders, from plumes that show from orbit to hairs: 5 km apart, then 1.6 km, 600 m,
  // 400 m and 140 m. They are bright along the ridges of the noise.
  let wander = broadNoise(vec3f(q, 90.0) / 410.0, 4);
  let patchy = textureSampleLevel(shapeNoise, linearRepeat, vec3f(q, 3.0) / 71.0, noiseLevel(71.0, footprint));
  // Further away, it turns with the great eddies.
  let turns = broadNoise(vec3f(q, 900.0) / 2900.0, 3);
  let wind = (turns.ga - 0.5) * vec2f(500.0, 1300.0) * smoothstep(300.0, 1000.0, length(q)) + vec2f(0.94 * q.x + 0.34 * q.y, 0.94 * q.y - 0.34 * q.x) + (patchy.ga - 0.5) * vec2f(6.0, 1.5) + (wander.ga - 0.5) * vec2f(60.0, 110.0);
  let plumes = textureSampleLevel(detailNoise, linearRepeat, vec3f(wind / vec2f(120.0, 31.0), 0.3), noiseLevel(31.0, footprint));
  let strings = textureSampleLevel(detailNoise, linearRepeat, vec3f(wind / vec2f(47.0, 9.7) + plumes.ba * 0.12, 0.5), noiseLevel(9.7, footprint));
  let threads = textureSampleLevel(detailNoise, linearRepeat, vec3f(wind / vec2f(19.0, 3.1), 0.7), noiseLevel(3.1, footprint));
  let hairs = textureSampleLevel(detailNoise, linearRepeat, vec3f(wind / vec2f(11.0, 2.3) + threads.ba * 0.3, 0.3), noiseLevel(2.3, footprint));
  let wisps = textureSampleLevel(detailNoise, linearRepeat, vec3f(wind / vec2f(4.7, 0.83) + hairs.ba * 0.3, 0.8), noiseLevel(0.83, footprint));
  let lines = 0.3 * fibre(plumes.g, falloff(2.5, 8.0, footprint)) + 0.27 * fibre(strings.g, falloff(0.8, 2.6, footprint)) +
    0.2 * fibre(threads.g, falloff(0.2, 0.8, footprint)) + 0.13 * fibre(hairs.g, falloff(0.12, 0.5, footprint)) +
    0.1 * fibre(wisps.g, falloff(0.05, 0.22, footprint));
  // Where there is less ice, only the strongest are left.
  var strands = 2.2 * smoothstep(0.0, 0.55, lines + 0.5 * (patchy.g + 0.6 * wander.g) - 0.74 + 0.5 * w.b);
  // From far out they are a veil that hides little.
  strands *= mix(1.0, 0.28, smoothstep(14.0, 40.0, frame.altitude * 1e-3) * smoothstep(0.75, 0.6, w.b));
  // Fleeces of ripples here and there.
  let grain = textureSampleLevel(detailNoise, linearRepeat, vec3f(wind / vec2f(5.2, 3.4), 0.2), log2(max(footprint * 30.0, 1.0))).r;
  let ripples = smoothstep(0.62, 0.85, patchy.r + 0.5 * (patchy.g - 0.5)) * smoothstep(0.35, 0.8, grain) * falloff(0.02, 0.1, footprint);
  // Storms reach higher.
  let depth = 1.1 * w.b * falloff(8.0, 12.0, w.g * HIGHEST_CLOUD) * mix(strands, 1.0, 0.25 * w.b * w.b) + 0.14 * ripples * smoothstep(0.02, 0.2, w.b);
  // Thick ice billows, and has a side that is turned to the light.
  let folds = vec2f(61.0, 14.0);
  let bulge = textureSampleLevel(shapeNoise, linearRepeat, vec3f(wind / folds, 0.1), log2(max(footprint * 7.0, 1.0)));
  let ahead = textureSampleLevel(shapeNoise, linearRepeat, vec3f((wind + towards * 0.8) / folds, 0.1), log2(max(footprint * 7.0, 1.0)));
  let relief = clamp(1.0 + 3.0 * w.b * w.b * (bulge.r + 0.6 * bulge.b - ahead.r - 0.6 * ahead.b), 0.35, 1.5);
  return vec2f(depth * mix(1.0, 0.5 + bulge.r, w.b), relief);
}

/// Light of the ice where a ray meets its sheet, and in a how much passes through.
fn cirrusAt(dir: vec3f, t: f32, path: Path) -> vec4f {
  let p = zenithPoint(dir, t);
  let n = normalize(p + vec3f(0.0, EARTH_KM, 0.0));
  let q = planeAt(p);
  let footprint = t * frame.pixelAngle / max(abs(dot(n, dir)), 0.15);
  let w = weatherAt(q, footprint);
  let high = veilShare();
  var ice = vec2f(0.0, 1.0);
  if (high < 1.0 && w.b > 0.01) { ice = fibresAt(q, w, localDirection(n, frame.sun).xz, footprint); }
  if (high > 0.0) { ice = mix(ice, vec2f(veilDepth(q, footprint), 1.0), high); }
  if (ice.x < 0.001) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  // The gaps in veils are wider than they are high, so that a slanting look does not close them.
  let slant = ice.x / max(abs(dot(n, dir)), mix(0.12, 0.45, high))
    // Within the ice there is nothing to see but haze, not a sheet with an edge.
    * smoothstep(0.0, 1.6, abs(frame.altitude * 1e-3 - CIRRUS_KM));
  let through = exp(-slant);
  let sunCosine = dot(n, frame.sun);
  let cosine = dot(dir, frame.sun);
  let phase = 0.55 * henyeyGreenstein(cosine, 0.78) + 1.05 * henyeyGreenstein(cosine, 0.1) + 0.11 * w.b;
  var light = frame.sunlight * (ice.y * phase * softRed(lightThrough(CIRRUS_KM, sunCosine)) + skyLight(CIRRUS_KM, sunCosine) * 0.3);
  if (sunCosine < 0.02) {
    let toMoon = dot(dir, frame.moon);
    light += frame.moonlight * MOON_TINT * lightThrough(CIRRUS_KM, dot(n, frame.moon)) * (0.55 * henyeyGreenstein(toMoon, 0.78) + 0.09);
  }
  if (sunCosine < -0.05 && w.g > 0.3) { light += 0.5 * lightning(q, 9.0, w.g * HIGHEST_CLOUD); }
  return vec4f(light * (1.0 - through), through);
}
