// Marches the great storm and lays it behind, before or between the other clouds. A pass of its own,
// so that weather without it pays nothing.

@group(0) @binding(40) var surfaceDistance: texture_2d<f32>;
@group(0) @binding(41) var<storage, read> ambient: Ambient;
@group(0) @binding(42) var cloudColor: texture_2d<f32>;
@group(0) @binding(43) var cloudDistance: texture_2d<f32>;

/// How far the storm has condensed, once the high clouds have made room for it.
fn tempestFormed() -> f32 { return saturate((frame.tempest.w - 0.25) / 0.75); }

/// Density at full detail, as `sampleCloud` returns it, of a point relative to the centre.
fn sampleTempest(v: vec3f, footprint: f32) -> CloudSample {
  let radius = length(v.xz);
  let angle = atan2(v.z, v.x) - frame.tempest.z;
  let field = textureSampleLevel(tempestField, linearRepeat, tempestCoord(angle, radius, v.y, TEMPEST_FIELD_SIZE), 0.0);
  var d = field.r + max(TEMPEST_INNER - radius, 0.0) + max(v.y - TEMPEST_TOP, 0.0) + (1.0 - tempestFormed()) * 1500.0;
  let hanging = smoothstep(25000.0, 31000.0, radius) * smoothstep(8200.0, 10000.0, v.y) * falloff(11200.0, 12300.0, v.y);
  let boiling = (1.0 - 0.75 * field.a) * (1.0 - 0.85 * hanging);
  let lesser = 0.6 * TEMPEST_LUMPS * boiling + TEMPEST_DETAIL;
  let reach = field.b * ENVELOPE_REACH + field.a * TEMPEST_RIBS * 0.7 + hanging * TEMPEST_POUCHES * 0.5 + lesser;
  if (d > reach) { return emptySpace((d - reach) * 0.75 + 40.0); }

  // Turns with the storm.
  let c = vec3f(cos(angle) * radius, v.y, sin(angle) * radius);
  let shape = textureSampleLevel(shapeTile, linearRepeat, c / 11000.0, 0.0);
  let billow = shapeRelief(shape);
  var fold = billow;
  d -= field.b * billow * (1.0 - field.a) * (1.0 - hanging);
  if (field.a > 0.0) {
    // Around the axis in whole periods, and rising like a screw.
    let turn = angle / (2.0 * PI);
    let sheet = textureSampleLevel(shapeTile, linearRepeat, vec3f(turn * 5.0, v.y / 5200.0 + turn, radius / 16000.0), 0.0);
    // Plates that lean out further towards their upper edge, each made of thinner ones.
    let level = v.y + 2600.0 * turn + (sheet.g - 0.5) * 1800.0;
    let broad = fract(level / 2600.0);
    let thin = fract(level / 650.0);
    let plate = (broad * falloff(0.6, 1.0, broad) - 0.29) + 0.24 * (thin * falloff(0.6, 1.0, thin) - 0.29);
    d -= field.a * (TEMPEST_RIBS * plate + 700.0 * (sheet.r - 0.45));
    fold = mix(billow, 1.3 * plate + 0.8 * (sheet.r - 0.45), field.a);
  }
  if (hanging > 0.0) {
    let pouch = textureSampleLevel(shapeTile, linearRepeat, c / 14000.0, 0.0).b - 0.45;
    d -= hanging * TEMPEST_POUCHES * pouch;
    fold = mix(fold, 1.4 * pouch, hanging);
  }
  if (d > lesser) { return emptySpace((d - lesser) * 0.6 + 30.0); }

  // Each size of billows sits on the last, and is a third of it.
  let warp = (shape.gag - 0.5) * 450.0;
  let lumps = shapeRelief(textureSampleLevel(shapeTile, linearRepeat, (c + warp).zxy / 3700.0, log2(max(footprint / 14.0, 1.0))));
  d -= TEMPEST_LUMPS * boiling * lumps;
  fold += 0.5 * lumps * boiling;
  if (d > TEMPEST_DETAIL) { return emptySpace((d - TEMPEST_DETAIL) * 0.6 + 15.0); }
  let detail = textureSampleLevel(detailTile, linearRepeat, (c + warp * 0.5) / 1100.0, log2(max(footprint / 4.3, 1.0)));
  // The plates look polished from close by without it.
  d -= TEMPEST_DETAIL * mix(boiling, 1.0, 0.7) * (detail.r - 0.45);
  fold += 0.5 * field.a * (detail.r - 0.45);
  if (footprint < 7.0 && d < TEMPEST_FINE) {
    let fine = textureSampleLevel(detailTile, linearRepeat, (c + warp * 0.2).zxy / 300.0, log2(max(footprint / 1.2, 1.0)));
    d -= TEMPEST_FINE * (fine.r - 0.45) * falloff(2.5, 7.0, footprint);
  }
  let edge = smoothstep(0.0, 1.0, -d / (26.0 + footprint));
  var core = 0.55 + 0.45 * smoothstep(0.0, 400.0, -d);
  // Shreds drift through the inside.
  let inside = smoothstep(120.0, 420.0, -d) * falloff(3.0, 10.0, footprint);
  core *= mix(1.0, 0.03 + 3.0 * smoothstep(0.5, 0.72, detail.b), inside);
  fold = mix(fold, 0.4 * fold + 4.0 * (detail.b - 0.62), inside);
  return CloudSample(edge * core * field.g * tempestFormed(), max(d * 0.5, 0.0), max(-d, 0.0), vec2f(fold, lumps), 0.0);
}

/// Light that lightning within the storm sends through a point.
fn stormFlash(p: vec3f, cloud: CloudSample) -> vec3f {
  // From within, folds glow and bulges stand out dark.
  return LIGHTNING_COLOR * stormGlow(p) * clamp(1.0 - 0.6 * cloud.relief.x, 0.6, 1.5);
}

/// Light that a sample at `p`, or `v` relative to the centre, sends to the camera.
fn tempestSource(v: vec3f, p: vec3f, cloud: CloudSample, footprint: f32, noise: f32, mu: f32, phase: f32, sky: vec3f, ground: vec3f) -> vec3f {
  let depths = tempestDepths(v + frame.light * 500.0);
  var tau = 0.0;
  var start = 0.0;
  // Far from the sun it makes no difference how the cloud nearby is shaped.
  for (var j = 0; j < 3 && depths.r < 100.0; j++) {
    let stop = array(60.0, 200.0, 520.0)[j] * max(1.0, footprint / 40.0);
    let at = v + frame.light * mix(start, stop, 0.25 + 0.5 * noise);
    tau += sampleTempest(at, footprint + (stop - start) * 0.3).density * (stop - start) * TEMPEST_EXTINCTION;
    start = stop;
  }
  tau += depths.r;
  // Snow-white where the sun gets in, by countless bounces that reach far into the cloud.
  let sun = phase * exp(-tau) + octaveScattering(mu, tau, vec3f(0.0)).sun + 0.09 * exp(-0.12 * tau) + 0.03 * exp(-0.04 * tau);
  // Little gets into the folds.
  let open = clamp(1.0 + 1.2 * cloud.relief.x, 0.25, 1.7) / (1.0 + 0.004 * cloud.depth);
  // Within the wall, what light there is comes in under its edge.
  let radius = length(v.xz);
  let within = falloff(21000.0, 25000.0, radius) * smoothstep(6000.0, 9000.0, radius) * falloff(3500.0, 6500.0, v.y);
  let below = mix(1.0, 2.6 * exp(-max(v.y - 700.0, 0.0) / 1300.0), within);
  let around = 1.0 / (1.0 + 0.06 * min(depths.gba, vec3f(mix(150.0, 60.0, within))));
  let gloom = tempestGloom(p) * (1.0 - around.x) * smoothstep(6000.0, 8000.0, radius);
  // On its long way through water and ice it loses its red.
  let deep = mix(vec3f(0.5, 0.95, 0.85), vec3f(1.0), exp(-0.03 * tau));
  return directLight(v.y) * deep * sun * mix(1.0, open, 0.6)
    + (sky * (around.x + 0.35 * around.z) + ground * (around.y * below + 0.35 * around.z)) * open * underTempest(gloom)
    + stormFlash(p, cloud);
}

/// Where a ray crosses the cylinder that holds the storm.
fn tempestSpan(dir: vec3f) -> vec2f {
  let o = -frame.tempest.xy;
  let a = max(dot(dir.xz, dir.xz), 1e-6);
  let b = dot(o, dir.xz);
  let disc = b * b - a * (dot(o, o) - sq(TEMPEST_REACH));
  if (disc <= 0.0) { return vec2f(1.0, 0.0); }
  var span = max((vec2f(-b) + vec2f(-1.0, 1.0) * sqrt(disc)) / a, vec2f(0.0));
  let top = intersectShell(dir, TEMPEST_TOP);
  let above = frame.altitude > TEMPEST_TOP;
  if (above && top.x < 0.0) { return vec2f(1.0, 0.0); }
  return select(vec2f(span.x, min(span.y, top.y)), vec2f(max(span.x, top.x), min(span.y, top.y)), above);
}

@fragment
fn marchTempest(in: FullscreenVarying) -> CloudLayer {
  let texel = vec2i(in.position.xy);
  let others = textureLoad(cloudColor, texel, 0);
  let othersAt = textureLoad(cloudDistance, texel, 0).r;
  let uv = in.uv + frame.cloudJitter / frame.cloudSize;
  let dir = viewRay(uv);
  let span = tempestSpan(dir);
  let surface = textureLoad(surfaceDistance, vec2u(clamp(uv, vec2f(0.0), vec2f(0.9999)) * frame.size), 0).r;
  var end = min(span.y, surface);
  if (others.a < 0.01) { end = min(end, othersAt); }
  var t = span.x;
  if (t >= end) { return CloudLayer(others, vec4f(othersAt)); }

  let noise = dither(in.position.xy - 0.5, frame.index);
  let mu = dot(dir, frame.light);
  let phase = cloudPhase(mu);
  // Below so much cloud, light from the sky is as grey as the cloud.
  let hidden = belowTempest(tempestGloom(vec3f(0.0)));
  let sky = mix(ambient.sky / hidden, vec3f(luminance(ambient.sky / hidden)), 0.75);
  let ground = mix(ambient.ground / hidden, vec3f(luminance(ambient.ground / hidden)), 0.75);
  var through = 1.0;
  var light = vec3f(0.0);
  var distance = 0.0;
  var weight = 0.0;
  var first = true;
  var lit = vec3f(0.0);
  var refresh = true;
  var i = 0;
  while (through > 0.04) {
    // As in `marchClouds`, neighbours look for their next samples together, and then shade them.
    var p: vec3f;
    var v: vec3f;
    var footprint: f32;
    var cloud: CloudSample;
    for (; i < 110 && t < end; i++) {
      p = dir * t;
      v = toTempest(p);
      footprint = t * frame.pixelAngle;
      cloud = sampleTempest(v, footprint);
      if (cloud.density >= 0.001) { break; }
      t += cloud.gap * max(1.0, f32(i) / 30.0) + footprint * (2.5 + 0.1 * f32(i));
      first = true;
    }
    if (i >= 110 || t >= end) { break; }
    i++;
    var stride = (11.0 + footprint * 2.4) * (1.0 + 3.0 * (1.0 - through)) / max(sqrt(cloud.density), 0.2);
    // Thin shreds nearby would show the pattern of the noise otherwise.
    stride = min(stride, 60.0 + 10.0 * footprint);
    if (first) {
      // From within the cloud, a random first step would give what is next to the camera a random weight.
      stride *= select(0.3 + noise, 0.8, t == 0.0);
      first = false;
      refresh = true;
    }
    // Two samples share their light.
    if (refresh) { lit = tempestSource(v, p, cloud, footprint, fract(noise + 0.618 * f32(i)), mu, phase, sky, ground); }
    refresh = !refresh;
    let stepThrough = exp(-cloud.density * TEMPEST_EXTINCTION * stride);
    let absorbed = through * (1.0 - stepThrough);
    light += absorbed * lit;
    distance += absorbed * t;
    weight += absorbed;
    through *= stepThrough;
    t += stride;
  }
  if (weight <= 0.0) { return CloudLayer(others, vec4f(othersAt)); }
  distance /= weight;
  if (through <= 0.04) {
    light /= 1.0 - through;
    through = 0.0;
  }
  let haze = airTowards(uv, dir, distance);
  let storm = vec4f(light * haze.a + haze.rgb * (1.0 - through), through);
  return layClouds(storm, distance, others, othersAt);
}
