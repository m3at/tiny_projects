// Everything natural that a camera sees, one ray per pixel.

struct BackdropOut {
  // Radiance times exposure; in alpha, how much of the space beyond shows through, for the stars.
  @location(0) color: vec4f,
  // Metres to what is seen, 1e12 for space.
  @location(1) distance: f32,
}

/// Length of the ray ahead of the camera within the shell between two heights, for a thin layer that glows. `begin` is
/// how far beyond the lowest point of the ray the camera is.
fn chord(path: Path, begin: f32, low: f32, high: f32) -> f32 {
  let r = EARTH_KM + path.bottom;
  let across = vec2f(low, high) - path.bottom;
  let half = sqrt(max(across * (across + 2.0 * r), vec2f(0.0)));
  // On the way down, and on the way up again.
  let near = max(-half.x - max(-half.y, begin), 0.0);
  return near + select(max(half.y - max(half.x, begin), 0.0), 0.0, path.hits);
}

/// The night sky glows by itself: a thin line of pale green at 95 km, and a faint red veil over it.
fn airglow(dir: vec3f, path: Path) -> vec3f {
  let altitude = frame.altitude * 1e-3;
  let within = altitude < 85.0;
  // From below, all rays meet it once.
  let begin = select((EARTH_KM + altitude) * dot(dir, frame.zenith), select(0.0, -1e6, path.hits), within);
  let green = chord(path, begin, 93.5, 96.0) + 0.25 * chord(path, begin, 90.0, 99.0);
  let red = chord(path, begin, 100.0, 118.0) + 0.6 * chord(path, begin, 118.0, 145.0) + 0.3 * chord(path, begin, 145.0, 190.0);
  let light = vec3f(0.72, 1.0, 0.62) * green * 1.2e-9 + vec3f(1.0, 0.42, 0.36) * red * 3.2e-11;
  // From below it only lifts the black a little, and looks grey.
  return select(light, vec3f(luminance(light)) * vec3f(0.75, 1.0, 1.25) * 0.13, within);
}

/// Curtains of light around the magnetic poles, on the side of the night.
fn aurora(dir: vec3f, path: Path) -> vec3f {
  if (frame.altitude < 1e6 || path.bottom > 260.0) { return vec3f(0.0); }
  var light = vec3f(0.0);
  var heights = array(104.0, 118.0, 140.0, 175.0, 235.0);
  var hues = array(vec3f(0.5, 0.75, 0.5), vec3f(0.16, 1.0, 0.4), vec3f(0.14, 0.8, 0.36), vec3f(0.2, 0.36, 0.22), vec3f(0.42, 0.07, 0.12));
  for (var side = 0; side < 2; side++) {
    // The southern one lies towards 107° E, the northern one beyond the pole from here.
    let pole = select(vec3f(0.0897, 0.1342, 0.9869), vec3f(-0.0897, -0.1342, -0.9869), side == 1);
    // It reaches further towards the equator at midnight.
    let axis = normalize(pole + 0.055 * (frame.sun - pole * dot(pole, frame.sun)));
    for (var i = 0; i < 5; i++) {
      let height = heights[i];
      let shell = intersectShell(dir, height * 1e3) * 1e-3;
      if (shell.y <= 0.0) { continue; }
      for (var k = 0; k < 2; k++) {
        if (k == 1 && path.hits) { continue; }
        let t = select(shell.x, shell.y, k == 1);
        let n = normalize(zenithPoint(dir, t) + vec3f(0.0, EARTH_KM, 0.0));
        let away = degrees(acos(clamp(dot(n, axis), -1.0, 1.0)));
        if (away < 12.0 || away > 30.0) { continue; }
        let dark = smoothstep(-0.08, -0.24, dot(n, frame.sun));
        let bent = textureSampleLevel(shapeNoise, linearRepeat, n * 2.3 + vec3f(0.0, frame.time * 0.0007, 0.0), 2.0);
        let across = away - 20.5 - 9.0 * (bent.g - 0.5) - 3.0 * (bent.a - 0.5);
        // Two arcs, in folds, over a faint glow.
        let folds = textureSampleLevel(shapeNoise, linearRepeat, n * 9.0 + vec3f(frame.time * 0.002, 0.0, 0.0), 0.0);
        let arcs = exp(-sq(across + 2.0 * (folds.g - 0.5)) * 2.2) + 0.6 * exp(-sq(across - 2.6 + 2.5 * (folds.a - 0.5)) * 3.0);
        let glow = 0.14 * exp(-across * across * 0.09);
        let rays = 0.35 + 1.3 * sq(textureSampleLevel(shapeNoise, linearRepeat, n * 41.0, 0.0).g);
        let slant = 1.0 / max(abs(dot(n, dir)), 0.07);
        let hue = hues[i];
        light += hue * dark * (arcs * rays + glow) * min(slant, 3.0);
      }
    }
  }
  return light * 1.5e-6;
}

/// The sun behind the Earth, or just out of sight: light that the lowest air bends and scatters forward around the
/// limb. It went the longest way through the air and comes out golden, orange and red towards the ground.
fn ringOfDawns(dir: vec3f, path: Path, scattered: vec3f) -> vec3f {
  let behind = acos(clamp(dot(dir, frame.sun), -1.0, 1.0));
  // Above the limb where the ray passes, or below it where it meets the ground.
  if (behind > 0.5 || path.bottom > 420.0 || path.bottom < -900.0) { return scattered; }
  let r = EARTH_KM + frame.altitude * 1e-3;
  // How deep the eye is in the shadow. The ring fades by a thousand while the sun sinks behind the Earth. Eyes get
  // used to that, down to the lamps of cities.
  let depth = max(asin(min(EARTH_KM / r, 1.0)) - acos(clamp(-dot(frame.zenith, frame.sun), -1.0, 1.0)), 0.0);
  let faded = mix(1.0, exp(-depth / 0.021) + 0.0055, smoothstep(5e6, 2e7, frame.altitude));
  let deep = smoothstep(0.0, 0.03, depth) * smoothstep(5e6, 2e7, frame.altitude);
  let around = exp(-sq(behind / 0.26));
  let nearest = exp(-max(behind - 0.02, 0.0) / 0.02);
  // Out into space: red, gold, and a violet edge that fades away. The eye's own glare is part of it.
  let height = max(path.bottom, 0.0);
  let red = exp(-sq(height / 17.0)) * vec3f(1.0, 0.36, 0.03) + 0.4 * exp(-sq(height / 38.0)) * vec3f(1.0, 0.27, 0.05);
  let violet = 0.05 * exp(-height / 46.0) * vec3f(0.55, 0.42, 1.0);
  // Down onto the dark side: the glow of all the air that the light crosses on its way.
  let inside = 0.022 * exp(path.bottom / 170.0) * vec3f(1.0, 0.33, 0.1) + 0.2 * exp(path.bottom / 34.0) * vec3f(1.0, 0.24, 0.02);
  let glow = select(red + violet, inside * smoothstep(-900.0, -400.0, path.bottom) * smoothstep(8e6, 2.6e7, frame.altitude), path.hits) * around * smoothstep(0.5, 0.3, behind);
  let bead = (16.0 * exp(-behind / 0.014) + 1.6 * exp(-behind / 0.045)) * exp(-sq(height / 24.0)) * vec3f(1.0, 0.86, 0.62) * f32(!path.hits);
  // Around the whole disc it outshines the blue of the high air.
  let blue = mix(1.0, 0.02, around * deep * (1.0 - nearest));
  return scattered * select(blue * faded, 1.0, path.hits) + frame.sunlight * 4e-3 * faded * (glow * mix(0.25, 1.0, deep) * smoothstep(5e6, 2e7, frame.altitude) + bead);
}

/// Adds the light of the air between two distances, and dims what is behind.
fn addAir(seen: ptr<function, Air>, path: Path, dir: vec3f, near: f32, far: f32, noise: f32, veil: f32) {
  let t = mix(near, far, 0.25 + 0.5 * noise);
  let height = heightAlong(path, dir, t);
  let m = mediumAt(height);
  let passed = exp(-m.extinction * (far - near));
  (*seen).light += veil * (*seen).through * airSource(m, height, dir, t, 1.0) * (1.0 - passed) / m.extinction;
  (*seen).through *= passed;
}

fn addClouds(seen: ptr<function, Air>, clouds: Clouds) {
  (*seen).light += (*seen).through * clouds.light;
  (*seen).through *= clouds.through;
}

/// What glows above the air that `mediumAt` knows, along a ray that misses it, seen from out there.
fn aboveAir(dir: vec3f, path: Path) -> vec3f {
  let lowest = -(EARTH_KM + frame.altitude * 1e-3) * dot(dir, frame.zenith);
  var light = meteorLight(dir, path);
  if (lowest > 0.0) { light += ringOfDawns(dir, path, vec3f(0.0)) + select(vec3f(0.0), aurora(dir, path), frame.panorama < 0.5); }
  if (dot(frame.zenith, frame.sun) < 0.4) {
    light += airglow(dir, path) * smoothstep(-0.12, -0.26, cosineAlong(dir, max(lowest, 0.0), 95.0, frame.sun));
  }
  return light;
}

@fragment
fn backdrop(in: FullscreenVarying) -> BackdropOut {
  let dir = viewRay(in.uv + frame.jitter / frame.size);
  let noise = dither(in.position.xy, frame.index);
  var path = pathAlong(dir);
  if (frame.altitude < 60.0) {
    let met = meetWaves(dir, select(-1.0, path.end * 1e3, path.hits)) * 1e-3;
    path.hits = met > 0.0;
    if (path.hits) { path.end = met; }
    path.low = min(path.low, path.end);
  }
  if (path.end <= path.start) {
    let light = celestial(dir) + aboveAir(dir, path);
    return BackdropOut(vec4f(min(light * frame.exposure, vec3f(60000.0)), 1.0), 1e12);
  }

  smallClouds = 1.0 - smoothstep(2.5e5, 9e5, frame.altitude) *
    smoothstep(-0.12, -0.26, cosineAlong(dir, select(path.low, path.end, path.hits), 1.0, frame.sun));
  var clouds = Clouds(vec3f(0.0), 1.0, 0.0);
  let pictured = planetShare(cosineAlong(dir, select(path.low, path.end, path.hits), 0.0, frame.sun));
  if (pictured < 1.0) { clouds = marchClouds(dir, path, noise); }
  if (pictured > 0.0) {
    let flat = planetClouds(dir, path);
    clouds = Clouds(mix(clouds.light, flat.light, pictured), mix(clouds.through, flat.through, pictured), mix(clouds.distance, flat.distance, pictured));
  }
  var beyond = vec3f(0.0);
  if (clouds.through > 0.01) {
    if (path.hits) { beyond = surfaceLight(dir, path.end, noise); } else { beyond = celestial(dir); }
  }

  // Air, with the clouds where they are.
  let toLow = path.low - path.start;
  let fromLow = path.end - path.low;
  let steps = select(12, 10, frame.panorama > 0.5);
  let share = pow(toLow, 0.4) / (pow(toLow, 0.4) + pow(fromLow, 0.4) + 1e-6);
  let before = i32(round(clamp(f32(steps) * share, select(0.0, 3.0, toLow > 0.5), f32(steps) - select(0.0, 3.0, fromLow > 0.5))));
  let after = steps - before;
  // Photographs from orbit are printed with less of the blue veil than there is, except towards the limb.
  let down = cosineAlong(dir, path.end, 0.0, -dir);
  let veil = 1.0 - 0.91 * f32(path.hits) * smoothstep(0.02, 0.38, down) * smoothstep(18.0, 48.0, frame.altitude * 1e-3);
  var seen = Air(vec3f(0.0), vec3f(1.0));
  var pending = clouds.through < 0.999;
  var last = path.start;
  for (var i = 0; i < steps; i++) {
    var next = 0.0;
    if (i < before) {
      next = path.low - toLow * sq(f32(before - i - 1) / f32(before));
    } else {
      next = path.low + fromLow * sq(f32(i - before + 1) / f32(after));
    }
    if (pending && next > clouds.distance) {
      let there = max(clouds.distance, last);
      addAir(&seen, path, dir, last, there, noise, veil);
      addClouds(&seen, clouds);
      last = there;
      pending = false;
      // Nothing shows from behind them.
      if (clouds.through == 0.0) { break; }
    }
    addAir(&seen, path, dir, last, next, noise, veil);
    last = next;
  }
  if (pending) { addClouds(&seen, clouds); }
  let through = seen.through;
  // Much of the haze is lower than the clouds, and lies in their shadows.
  var light = seen.light * (1.0 - 0.75 * (1.0 - sunlit) * sq(clouds.through));
  light += through * beyond;
  // In the dusk, eyes lose the colours, which up there would be an ink too blue to believe.
  let ink = 0.55 * smoothstep(-0.12, -0.2, dot(frame.zenith, frame.sun)) * smoothstep(8e3, 2e4, frame.altitude) * falloff(2e5, 8e5, frame.altitude);
  if (ink > 0.0) { light = mix(light, luminance(light) * vec3f(0.8, 0.98, 1.45), ink); }
  if (frame.panorama < 0.5) { light += aurora(dir, path); }
  if (frame.altitude > AIR_KM * 1e3) { light = ringOfDawns(dir, path, light); }

  if (dot(frame.zenith, frame.sun) < 0.4) {
    // Only where it is dark at the height of the glow.
    let t = select(path.low, path.end, path.hits);
    let dark = smoothstep(-0.12, -0.26, cosineAlong(dir, t, 95.0, frame.sun));
    if (dark > 0.0) { light += airglow(dir, path) * dark * mix(vec3f(1.0), through, f32(frame.altitude < 9e4)); }
  }

  // From the sea it is seen through air and clouds, from orbit in front of them.
  light += villageLights(dir, clouds);
  light += meteorLight(dir, path) * select(through, vec3f(1.0), frame.altitude > AIR_KM * 1e3);

  var distance = path.end;
  if (!path.hits) { distance = 1e9; }
  if (clouds.through < 0.6) { distance = clouds.distance; }
  let open = select(luminance(through), 0.0, path.hits);
  return BackdropOut(vec4f(min(light * frame.exposure, vec3f(60000.0)), open), distance * 1e3);
}
