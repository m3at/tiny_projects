// The clouds of a whole hemisphere, from the picture of planet_bake.wgsl: from so far out they are flat, and all that a
// march could add is the light on their tops. Lengths in kilometres.

/// How far this takes the place of the clouds with a height: from above the scenes in low orbits, and by day.
fn planetShare(sunCosine: f32) -> f32 {
  return smoothstep(PLANET_FROM, 1.2 * PLANET_FROM, frame.altitude) * smoothstep(-0.17, -0.06, sunCosine) * f32(frame.panorama < 0.5);
}

fn planetIn(q: vec2f, footprint: f32) -> vec4f {
  let uv = vec2f(q.x, -q.y) / (2.0 * PLANET_KM) + 0.5;
  let lod = log2(max(footprint * f32(textureDimensions(weatherMap).x) / (2.0 * PLANET_KM), 1.0));
  let now = textureSampleLevel(weatherMap, linearClamp, uv, PLANET_LAYER, lod);
  if (weatherChange.x == 0.0) { return now; }
  return mix(now, textureSampleLevel(weatherNext, linearClamp, uv, PLANET_LAYER, lod), weatherChange.x);
}

/// Share of the sun that reaches the ground.
fn planetShade(q: vec2f, toSun: vec3f, footprint: f32) -> f32 {
  let w = planetIn(q + toSun.xz / max(toSun.y, 0.1) * 5.0, footprint);
  return (1.0 - 0.7 * w.r) * (1.0 - 0.9 * w.g) * (1.0 - 0.4 * w.b);
}

fn planetClouds(dir: vec3f, path: Path) -> Clouds {
  if (!path.hits) { return Clouds(vec3f(0.0), 1.0, 0.0); }
  let p = zenithPoint(dir, path.end);
  let n = normalize(p + vec3f(0.0, EARTH_KM, 0.0));
  let q = planeAt(p);
  let cosine = max(-dot(dir, n), 0.05);
  let footprint = path.end * frame.pixelAngle / max(cosine, 0.3);
  // Edges finer than a texel of the map, which is 10 km wide. Turned against each other, the noises do not seem to repeat.
  let coarse = textureSampleLevel(shapeNoise, linearRepeat, vec3f(q, 5.0) / 463.0, max(noiseLevel(463.0, footprint), 3.0));
  let bent = q + (coarse.ga - 0.5) * 60.0;
  let a = textureSampleLevel(shapeNoise, linearRepeat, vec3f(0.94 * bent.x - 0.34 * bent.y, 9.0, 0.34 * bent.x + 0.94 * bent.y) / 211.0, noiseLevel(211.0, footprint));
  let b = textureSampleLevel(shapeNoise, linearRepeat, vec3f(0.5 * bent.x - 0.87 * bent.y, 0.87 * bent.x + 0.5 * bent.y, 3.0) / 127.0, noiseLevel(127.0, footprint));
  let c = textureSampleLevel(shapeNoise, linearRepeat, vec3f(0.77 * bent.x + 0.64 * bent.y, 7.0, 0.77 * bent.y - 0.64 * bent.x) / 59.0, noiseLevel(59.0, footprint));
  // By less than what it moves, or it would be folded into worms.
  let at = q + (coarse.ga - 0.5) * 30.0 + (a.ga - 0.5) * 5.0;
  var w = planetIn(at, footprint);
  let d = textureSampleLevel(shapeNoise, linearRepeat, vec3f(0.26 * bent.x - 0.97 * bent.y, 1.0, 0.97 * bent.x + 0.26 * bent.y) / 31.0, noiseLevel(31.0, footprint));
  let lumps = 0.25 * (a.r - 0.56) + 0.4 * (b.r - 0.56) + 0.45 * (c.r - 0.56) + 0.35 * (d.r - 0.56);
  // Thin fields are single heaps with gaps between, if a pixel can show them.
  let heaps = 2.0 * smoothstep(-0.16, 0.16, lumps + 0.35 * (w.r - 0.2));
  w.r *= mix(1.0, heaps, 0.8 * falloff(4.0, 13.0, footprint) * smoothstep(0.6, 0.3, w.r));
  w.r = saturate(w.r + 3.2 * lumps * w.r * (1.0 - w.r));
  w.g = saturate(w.g + 2.2 * lumps * w.g * (1.0 - w.g));

  let toSun = localDirection(n, frame.sun);
  let sunCosine = toSun.y;
  // Slopes that face the sun, and what taller tops keep from those behind them.
  let level = toSun.xz / max(length(toSun.xz), 1e-3);
  let step = max(14.0, 1.5 * footprint);
  let height = HIGHEST_CLOUD * w.a + 5.0 * lumps * w.g;
  let ahead = HIGHEST_CLOUD * planetIn(at + level * step, footprint).a;
  let relief = clamp(1.0 + 0.11 * (height - ahead) * length(toSun.xz) / max(sunCosine, 0.22), 0.45, 1.3);

  let aloft = frame.sunlight * lightThrough(9.0, sunCosine) * smoothstep(-0.06, 0.25, sunCosine) * max(sunCosine, 0.04);
  // Pictures from orbit are balanced for the light down here, in which clouds are white.
  let through = lightThrough(1.5, sunCosine);
  let below = frame.sunlight * mix(through, vec3f(luminance(through)), 0.75) * vec3f(0.97, 1.0, 1.04) * max(sunCosine, 0.0);
  let sky = frame.sunlight * skyLight(2.0, sunCosine);
  // Ice scatters forward, so that a low sun or a slanting look shows more of it.
  let ice = 1.0 - pow(1.0 - w.b, 0.6 / max(cosine, 0.35));
  let white = (aloft * relief + 0.5 * sky) / PI;
  let grey = (below * mix(0.72, 1.12, smoothstep(0.1, 0.7, w.r)) * (1.0 + 1.6 * lumps) + 0.7 * sky) / PI;

  var clouds = Clouds(grey * 0.85 * w.r, 1.0 - w.r, 0.0);
  clouds.light = mix(clouds.light, white * mix(0.72, 1.0, w.g), w.g);
  clouds.through *= 1.0 - w.g;
  let veil = (aloft * 0.62 + sky) / PI * vec3f(0.9, 0.97, 1.06);
  clouds.light = mix(clouds.light, veil, ice * (1.0 - 0.7 * w.g));
  clouds.through *= 1.0 - ice * (1.0 - 0.7 * w.g);
  clouds.distance = max(path.end - 5.0 / cosine, path.start);
  return clouds;
}
