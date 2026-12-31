// What thunderstorms look like from far away: tops that the sun models, and flashes at night. Lengths in kilometres.

/// Height of a storm's top as seen from far away: a plain of ice, folded, with updraughts that shoot through it.
fn stormTop(q: vec2f, footprint: f32) -> f32 {
  let large = textureSampleLevel(shapeNoise, linearRepeat, vec3f(q, 11.0) / 71.0, noiseLevel(71.0, footprint) + 1.0);
  let small = textureSampleLevel(shapeNoise, linearRepeat, vec3f(q.y, 5.0, q.x) / 37.0, noiseLevel(37.0, footprint) + 1.0);
  return weatherAt(q, footprint).g * HIGHEST_CLOUD + 3.4 * smoothstep(0.62, 0.92, large.r) + 1.3 * large.b + 1.6 * small.a;
}

/// How the sun models such tops, relative to a level one: slopes, and the shadows that they throw on each other.
fn stormRelief(q: vec2f, towards: vec3f, footprint: f32) -> f32 {
  let level = towards.xz / max(length(towards.xz), 1e-3);
  let rise = max(towards.y, 0.05) / max(length(towards.xz), 0.05);
  let here = stormTop(q, footprint);
  // Over some texels of the noise, or they would show.
  let near = max(3.2, 2.0 * footprint);
  var light = clamp(1.0 + 1.1 * (here - stormTop(q + level * near, footprint)) / (near * max(rise, 0.3)), 0.3, 1.4);
  for (var d = 4.0; d < 13.0; d *= 2.6) {
    light *= 1.0 - 0.45 * smoothstep(0.0, 1.0, stormTop(q + level * d, footprint) - here - d * rise);
  }
  return light;
}

/// Flashes within the clouds at a place on the plane. Storms take turns, and each has bursts of a few strokes.
fn lightning(q: vec2f, height: f32, top: f32) -> vec3f {
  var light = 0.0;
  // Two populations, so that there is nearly always one somewhere.
  for (var i = 0; i < 2; i++) {
    let size = select(210.0, 130.0, i == 1);
    let cell = floor(q / size + f32(i) * 0.5);
    let own = hash31(vec3f(cell, 3.0 + f32(i)));
    let pace = frame.time * mix(0.22, 0.5, own) + own * 97.0;
    let burst = floor(pace);
    let at = (cell - f32(i) * 0.5 + 0.34 + 0.32 * vec2f(hash31(vec3f(cell, burst)), hash31(vec3f(cell, burst + 0.5)))) * size;
    let since = fract(pace) / mix(0.22, 0.5, own);
    // A leader, and return strokes that light the cloud from within for a tenth of a second each.
    var strokes = 0.0;
    for (var k = 0; k < 4; k++) {
      let begins = f32(k) * mix(0.09, 0.3, hash31(vec3f(cell.yx, burst + f32(k))));
      let age = since - begins;
      strokes += step(0.0, age) * exp(-max(age, 0.0) * 16.0) * mix(0.4, 1.0, hash31(vec3f(cell, burst + 9.0 + f32(k))));
    }
    let o = length(q - at);
    // Spread by the cloud it is in, 50 km wide with a bright core.
    light += strokes * (0.75 * exp(-o * o / 70.0) + 0.3 * exp(-o * o / 420.0));
  }
  return vec3f(0.66, 0.76, 1.0) * light * 1.8e-4 * smoothstep(5.0, 9.5, top) * smoothstep(0.0, 6.0, height);
}
