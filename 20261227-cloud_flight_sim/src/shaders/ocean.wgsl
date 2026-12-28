// Ocean shading: resolved wave slopes from the FFT cascades plus the statistics of whatever is
// too small to resolve, which together keep the sun glitter correct from wave height to orbit.
// Follows Bruneton et al. 2010, "Real-time Realistic Ocean Lighting".

var<storage, read> waveTail: array<f32, 32>;


/// Variance of slopes from waves shorter than about two footprints.
fn unresolvedVariance(footprint: f32) -> f32 {
  let k = PI / max(footprint, 0.01);
  let i = clamp(log2(k) * 2.0 + 20.0, 0.0, 30.99);
  let j = u32(i);
  return mix(waveTail[j], waveTail[j + 1u], fract(i));
}

// Whether what shows only from close above the water is drawn.
const CLOSE = true;

var mirror: texture_2d<f32>;

/// How much the waves stand out from a calm sea at a distance. Beyond, looking up what lies at the height
/// of the waves takes the place of meeting them, which is as good from high up.
fn relief(distance: f32) -> f32 {
  return select(0.0, falloff(250.0, 800.0, distance) * falloff(30.0, 60.0, frame.altitude), CLOSE);
}

/// Slope of the ripples between the shortest waves and the size of a pixel: those same waves again, turned and
/// at a fifth of their size.
fn ripples(xz: vec2f, across: vec2f, along: vec2f) -> vec2f {
  let fine = 1.0 / WAVE_LENGTHS[2];
  var sum = vec2f(0.0);
  var uv = waveOrigin[2].xy + xz * fine;
  var right = across * fine;
  var ahead = along * fine;
  var axis = vec2f(1.0, 0.0);
  for (var i = 0; i < 2; i++) {
    uv = turnedGrid(uv) - frame.time * vec2f(0.05, 0.02);
    right = turnedGrid(right);
    ahead = turnedGrid(ahead);
    axis = vec2f(0.6 * axis.x - 0.8 * axis.y, 0.8 * axis.x + 0.6 * axis.y);
    let slope = textureSampleGrad(waves, wavesSampler, uv, 2u, right, ahead).xy;
    sum += slope.x * axis + slope.y * turned(axis);
  }
  return sum;
}

/// Distance to the waves along a ray that meets a calm sea at `calm`, or never if that is negative.
fn castSea(dir: vec3f, calm: f32) -> f32 {
  // No crest is higher than this.
  let highest = 0.24 * frame.windSpeed;
  let start = max((frame.altitude - highest) / max(-dir.y, 1e-4), 0.0);
  if (relief(start) == 0.0 || (dir.y > 0.0 && frame.altitude > highest)) { return calm; }
  // By then a ray is below every trough, or above every crest.
  let end = min((sign(dir.y) * highest - frame.altitude) / dir.y, 1000.0);
  let across = dir * select(start, calm, calm > 0.0);
  let rest = shelter(-landHeight(across));
  var t = start;
  var before = vec2f(start, 1.0);
  var met = dir.y < 0.0;
  for (var i = 0; i < 24; i++) {
    let p = dir * t;
    let height = swell(p.xz, t * frame.pixelAngle, 2u).z * rest * relief(t);
    let gap = altitudeAt(p) - height;
    if (gap < 0.02) {
      // It went in between the last two steps.
      t = mix(before.x, t, before.y / max(before.y - gap, 1e-3));
      met = true;
      break;
    }
    before = vec2f(t, gap);
    // Waves are never steep enough to pass between two steps, except where they are too far to tell.
    t += max(gap / max(0.5 - dir.y, 0.1), 0.03 * t);
    if (t > end) { return calm; }
  }
  if (!met) { return -1.0; }
  for (var i = 0; i < 3; i++) {
    let p = dir * t;
    let wave = swell(p.xz, t * frame.pixelAngle, 3u) * rest * relief(t);
    let closing = dir.y - dot(wave.xy, dir.xz);
    t -= clamp((altitudeAt(p) - wave.z) / min(closing, -0.05), -0.01 * t, 0.01 * t);
  }
  return max(t, 0.1);
}

/// A few coarse steps through the clouds. Waves smear reflections so far that only a soft
/// brightening should remain.
fn reflectedClouds(p: vec3f, dir: vec3f, sky: vec3f) -> vec3f {
  if (dir.y < 0.02) { return sky; }
  let entry = CLOUD_FLOOR / dir.y;
  let span = min((CLOUD_HEIGHT * 0.7) / dir.y, 14000.0);
  // As in the middle of a cloud.
  let direct = directLight(1500.0);
  var through = 1.0;
  var light = vec3f(0.0);
  for (var i = 0; i < 4; i++) {
    let q = p + dir * (entry + span * sq((f32(i) + 0.5) / 4.0));
    if (max(abs(q.x), abs(q.z)) > CLOUD_RANGE * 0.8) { break; }
    let c = toCloudSpace(q);
    let density = meanDensity(c, CLIP_LEVELS - 1u);
    let stride = span * (2.0 * f32(i) + 1.0) / 16.0;
    let stepThrough = exp(-density * EXTINCTION * min(stride, 400.0));
    let depths = sampleLight(c, CLIP_LEVELS - 1u);
    let lit = octaveScattering(dot(dir, frame.light), depths.r, depths);
    let source = direct * lit.sun + mix(ambient.ground, ambient.sky, lit.sky);
    light += through * (1.0 - stepThrough) * source;
    through *= stepThrough;
  }
  return mix(sky, light + sky * through, 0.6);
}

/// `cloudShadow` spread at random by up to half a voxel, and by a fifth of the distance between levels.
/// The glitter would show the grid and the seams otherwise.
fn softCloudShadow(p: vec3f, noise: f32) -> f32 {
  var q = p + frame.light * min((CLOUD_FLOOR - altitudeAt(p)) / max(frame.light.y, 0.02), CLOUD_RANGE);
  let level = clipLevel(q, noise);
  let turn = noise * 40.0 * PI;
  let voxel = VOXEL * 2.0 * f32(1u << level);
  q += vec3f(cos(turn), 0.0, sin(turn)) * voxel * 0.5 * sqrt(fract(noise * 7.0));
  let tau = textureSampleLevel(lightField, linearRepeat, lightAt(toCloudSpace(q), level), 0.0).r;
  return shadowing(tau * falloff(CLOUD_RANGE * 0.8, CLOUD_RANGE, max(abs(q.x), abs(q.z))));
}

/// How much of the light from a direction the facets of the waves mirror to the eye.
fn glitter(view: vec3f, source: vec3f, slope: vec2f, heading: vec2f, variance: vec2f, cosView: f32) -> f32 {
  let h = normalize(view + source);
  let error = -h.xz / max(h.y, 0.05) - slope;
  let a = dot(error, heading);
  let b = dot(error, turned(heading));
  let pdf = exp(-0.5 * (a * a / variance.x + b * b / variance.y)) / (2.0 * PI * sqrt(variance.x * variance.y));
  let fresnel = WATER_F0 + (1.0 - WATER_F0) * schlick(dot(view, h));
  let visibility = 1.0 / (max(cosView, 0.05) + sqrt(variance.x + variance.y) * 0.5);
  return min(fresnel * pdf * visibility / (4.0 * sq(sq(max(h.y, 0.05)))), 60.0);
}

/// Light of the plankton: brilliant where the water is `stirred`, and on dark nights a faint shimmer
/// on the crests in drifts that currents have drawn out. `broad` is noise that varies over kilometres.
fn plankton(world: vec2f, fold: f32, stirred: f32, footprint: f32, broad: vec4f) -> vec3f {
  var drift = falloff(-0.05, 0.1, frame.moon.y) * smoothstep(0.45, 0.75, broad.g);
  if (stirred + drift < 0.01) { return vec3f(0.0); }
  if (drift > 0.0) {
    let swirl = shapeAt(vec3f(world / 4096.0 + broad.ga * 0.6, 0.2), 0.0).g;
    drift *= smoothstep(0.42, 0.75, swirl);
  }
  let turned = turnedGrid(world);
  let swarm = detailAt(vec3f(turned / 1024.0, frame.time * 0.03), footprint * 0.6).a;
  var sparkle = 0.055;
  // Further away single sparks would only show how they repeat.
  let near = falloff(0.15, 0.5, footprint);
  if (near > 0.0) {
    let spark = detailAt(vec3f(world / 16.0, frame.time * 0.15), footprint * 8.0).r;
    sparkle = mix(sparkle, sq(sq(spark)) + 0.04, near);
  }
  sparkle *= mix(1.0, smoothstep(0.3, 0.7, swarm), falloff(0.5, 2.5, footprint));
  let crests = 0.1 + smoothstep(0.0, 0.9, fold);
  return PLANKTON * sparkle * (0.14 * stirred + 0.06 * drift * crests);
}

/// Foam that the great storm tears off the crests and draws out into streaks along its way.
fn drawnFoam(p: vec3f, world: vec2f, footprint: f32) -> f32 {
  let o = p.xz - frame.tempest.xy;
  let radius = length(o);
  let bend = shapeAt(vec3f(world / 8192.0, 0.55), 0.0);
  let out = radius + 400.0 * bend.g;
  // Whole numbers of periods on the way around, 20 km from the centre 2.6, 1.1 and 0.4 km each.
  let turns = atan2(o.y, o.x) / (2.0 * PI) + 0.02 * bend.a;
  let bands = shapeAt(vec3f(out / 1100.0, turns * 48.0, frame.time * 0.003), 0.0);
  let threads = detailAt(vec3f(out / 230.0, turns * 113.0, 0.2), footprint / 1.8);
  let fine = detailAt(vec3f(out / 61.0, turns * 311.0, 0.7), footprint / 0.5);
  // In the eye the waves run in all directions.
  return smoothstep(3500.0, 6500.0, radius) * smoothstep(0.62, 1.05, 0.55 * bands.g + 0.2 * bend.b + 0.3 * threads.g + 0.25 * fine.g);
}

/// Light that the land mirrors in the water, and how much of the sky it hides from there.
fn reflectedLand(p: vec3f, dir: vec3f, spread: f32) -> vec4f {
  var hidden = 0.0;
  var at = p;
  var t = 14.0;
  let arch = archAhead(p, dir);
  for (var i = 0; i < 5; i++) {
    let q = p + dir * t;
    var above = altitudeAt(q) - landHeight(q);
    if (arch >= 0 && above < 0.0) { above = max(above, hollow(q, arch).x); }
    let part = smoothstep(-0.5, 0.5, -above / (t * (0.15 + spread)));
    if (part > hidden) {
      hidden = part;
      at = q;
    }
    t *= 2.4;
  }
  if (hidden == 0.0) { return vec4f(0.0); }
  let level = terrainLevel(at.xz);
  let field = sampleTerrain(at.xz, level);
  let normal = normalize(vec3f(-field.b, 1.0, -field.a));
  let cover = textureSampleLevel(terrainCover, linearRepeat, terrainAt(at.xz, level), level, 0.0);
  let rock = mix(vec3f(0.09, 0.08, 0.07), vec3f(0.26, 0.24, 0.21), cover.r * cover.g);
  // The roof of an arch is not as green as its top.
  let albedo = mix(rock, vec3f(0.03, 0.05, 0.015), smoothstep(0.7, 0.85, normal.y) * f32(arch < 0));
  // Whether the sun reaches it, from one look.
  let above = at + frame.light * 120.0;
  let sunny = smoothstep(-20.0, 20.0, altitudeAt(above) - landHeight(above));
  let direct = directLight(0.0) * (max(dot(normal, frame.light), 0.0) / PI * sunny + 0.01);
  return vec4f(albedo * (direct + 0.5 * (ambient.sky + ambient.ground)), hidden);
}

/// What the water at `p` mirrors of the aircraft from a direction, and how much of the sky it hides from there.
fn mirroredAircraft(p: vec3f, dir: vec3f) -> vec4f {
  if (!CLOSE || aircraft.mirrored == 0.0) { return vec4f(0.0); }
  let away = aircraft.parts[0][3].xyz - p;
  let range = max(dot(away, dir), 0.0);
  let q = p + dir * range;
  if (distance(q, p + away) > max(aircraft.hullEnds.y + 4.0, 9.0)) { return vec4f(0.0); }
  // The image is what a camera sees that is as far below the water as this one is above, its left and right
  // swapped.
  let clip = project(vec3f(q.x, 2.0 * aircraft.water - q.y, q.z));
  return aircraft.mirrored * textureSampleLevel(mirror, linearClamp, vec2f(0.5, 0.5) - 0.5 * clip.xy / clip.w, 0.0);
}

fn shadeOcean(dir: vec3f, distance: f32, in: SurfaceVarying, noise: f32) -> vec3f {
  var p = dir * distance;
  let flat = 1.0 - relief(distance);
  var slant = max(-dir.y - distance / EARTH_RADIUS, 0.0);
  if (flat < 1.0) { slant = max(dot(dir.xz, swell(p.xz, distance * frame.pixelAngle, 2u).xy) * (1.0 - flat) + slant, 0.0); }
  let heading = normalize(dir.xz + vec2f(1e-5, 0.0));
  let footprint = distance * frame.pixelAngle;
  let across = turned(heading) * footprint;
  let along = heading * footprint / max(slant, 0.02);

  var wave = sampleWaves(p.xz, across, along);
  if (distance < 1500.0 && flat > 0.0) {
    // Parallax-correct towards the displaced surface when flying low.
    for (var i = 0; i < 2; i++) {
      p = dir * (distance + flat * wave.height / min(dir.y, -0.12));
      wave = sampleWaves(p.xz, across, along);
    }
  }

  // Where plankton glows.
  var stirred = 0.0;
  var foam = 0.75 * smoothstep(0.14, 0.42, wave.breaking) * smoothstep(6.0, 13.0, frame.windSpeed);
  let world = p.xz + frame.worldCamera;

  var depth = 1000.0;
  var misty = 1.0;
  var reach = 0.0;
  // Share of the sky that an arch leaves.
  var lit = 1.0;
  if (distance < TERRAIN_RANGE) {
    let level = terrainLevel(p.xz);
    var field = sampleTerrain(p.xz, level);
    let arch = archAhead(p, vec3f(0.0));
    if (arch >= 0 && field.r > -1.0) {
      let room = hollow(p, arch).x;
      if (room > 0.0) {
        field = vec4f(-min(1.5 + 0.5 * room, 9.0), field.g, 0.0, 0.0);
        lit = archSky(p, arch);
      }
    }
    depth = max(-field.r, 0.0);
    reach = field.g;
    if (depth < 20.0) {
      let rest = shelter(depth) * smoothstep(0.0, 1.0, depth);
      wave.slope *= rest;
      wave.height *= rest;
      wave.fold *= rest;
      misty = textureSampleLevel(terrainCover, linearRepeat, terrainAt(p.xz, level), level, 0.0).b;
    }
    if (depth < 5.0) {
      let surf = breaker(depth, surfWander(world), length(along));
      foam = max(foam, surf.foam);
      stirred = 3.0 * surf.foam * surf.foam + 8.0 * surf.slope;
      wave.slope -= surf.slope * normalize(field.ba + 1e-4);
    }
  }
  var ruffle = 0.0;
  var laid = 0.0;
  var milk = 0.0;
  let gale = tempestWind(p);
  var spume = 0.0;
  if (gale > 0.0) {
    wave.slope *= 1.0 + 0.9 * gale;
    wave.height *= 1.0 + gale;
    ruffle = 0.6 * gale;
    spume = gale * max(drawnFoam(p, world, max(footprint, 0.25 * length(along))), 0.8 * smoothstep(0.35, 1.3, wave.fold));
  }
  if (in.wake.x < in.wake.y && distance < 9000.0) {
    let wake = wakeAt(p, in, footprint);
    laid = wake.froth;
    milk = wake.milk;
    foam = max(foam, wake.foam);
    ruffle = max(ruffle, wake.ruffle);
    stirred = max(stirred, 3.0 * wake.glow);
  }

  // Gusts roughen patches of water, visible as streaks from altitude.
  let gusts = shapeAt(vec3f(world / 16384.0, 0.3), 0.0);
  let gust = mix(0.55, 1.35, smoothstep(0.35, 0.65, gusts.g * 0.65 + gusts.a * 0.35));
  let near = select(0.0, falloff(0.04, 0.2, footprint), CLOSE);
  if (near > 0.0) { wave.slope += near * 0.55 * gust * ripples(p.xz, across, along); }
  let varianceAlong = 0.5 * gust * unresolvedVariance(length(along)) + 0.05 * ruffle + 1e-5;
  let varianceAcross = 0.5 * gust * unresolvedVariance(footprint) + 0.05 * ruffle + 1e-5;
  let spread = sqrt(varianceAlong + varianceAcross);

  let up = normalize(vec3f(p.x / EARTH_RADIUS, 1.0, p.z / EARTH_RADIUS));
  var normal = normalize(vec3f(-wave.slope.x, 1.0, -wave.slope.y) + vec3f(up.x, 0.0, up.z));
  // Facets that face away are hidden behind others.
  let view = -dir;
  let facing = dot(view, normal);
  if (facing < 0.02) { normal = normalize(normal + view * (0.02 - facing)); }
  let cosView = clamp(dot(view, normal), 0.02, 1.0);

  let fresnel = WATER_F0 + (1.0 - WATER_F0) * pow(1.0 - cosView, 5.0 * exp(-2.69 * spread)) /
    (1.0 + 22.7 * pow(spread, 1.5));

  var bounce = reflect(dir, normal);
  bounce.y = abs(bounce.y) + spread * 0.35;
  bounce = normalize(bounce);
  // Share of the sky that the surrounding slopes leave.
  var open = 1.0;
  var land = vec4f(0.0);
  if (depth < 60.0 && reach < 0.0) {
    open = lit * (0.3 - 0.7 * reach / sqrt(1.0 + reach * reach));
    land = reflectedLand(p, bounce, spread);
  }
  var sky = land.rgb;
  if (land.a < 1.0) {
    var above = skyRadiance(bounce);
    if (frame.night > 0.0) { above += mirroredBand(bounce); }
    if (frame.rare.x + frame.rare.y > 0.0) { above += mirroredRare(bounce); }
    sky = mix(reflectedClouds(p, bounce, above), sky, land.a);
  }

  sky = mix(mirroredBelowTempest(sky, p, bounce), sky, land.a);

  // Sun glitter: probability that a facet mirrors the sun into this pixel.
  // Close by, the water rushes past too fast for the noise to average out.
  var shadow = softCloudShadow(p, noise * smoothstep(1500.0, 4000.0, distance)) * ashShadow(p);
  var shade = 1.0;
  if (distance < 2000.0) {
    // Waves bend it out of shape.
    shade = aircraftShade(p + 2.5 * vec3f(wave.slope.x, 0.0, wave.slope.y), frame.light, 0.3);
    if (in.falling > 0u) { shade *= curtainShade(p, in); }
    let craft = mirroredAircraft(p, bounce);
    sky = sky * (1.0 - craft.a) + craft.rgb;
  }
  if (depth < 60.0) { shadow *= terrainShadow(p, reach, footprint, noise); }
  // Light from around it gets below a shadow so small.
  let sunlight = directLight(0.0) * shadow * mix(0.5, 1.0, shade);
  let variance = vec2f(varianceAlong, varianceAcross);
  let glint = glitter(view, frame.light, wave.slope - up.xz, heading, variance, cosView) * shade;

  var flecks = 0.0;
  if (near < 1.0) { flecks = (1.0 - near) * lace(world, foam, footprint); }
  if (near > 0.0) {
    flecks += near * froth(world, world, foam, footprint, 0.0);
    spume = mix(spume, froth(world, world, 0.7 * spume, footprint, 0.0), 0.8 * near);
  }

  // Light scattered back out of the water body, brighter through the crests.
  let deep = vec3f(0.004, 0.022, 0.05);
  let clean = mix(deep, vec3f(0.006, 0.034, 0.062), smoothstep(0.3, 0.8, gusts.g));
  let murk = mix(clean, vec3f(0.016, 0.034, 0.036), gale);
  let crest = clamp(0.5 + wave.height * 0.25, 0.0, 1.5);
  let around = skyOver(p);
  let downwelling = sunlight * max(frame.light.y, 0.0) / PI + around * open;
  // Light that comes in this low picks out every wave.
  let toCraft = trail[0].position - p;
  let lamps = lampLight(p) / PI * clamp(1.0 - dot(wave.slope, toCraft.xz) / max(toCraft.y, 1.0), 0.1, 3.0);
  // Bubbles and droplets make water in the beam of a lamp paler than its depths.
  let bubbly = murk + milk * vec3f(0.03, 0.12, 0.13);
  var body = (bubbly * downwelling + (murk + 0.015) * lamps) * (0.75 + 0.5 * crest);

  // Over the reefs the sand shows through, with red absorbed first.
  if (depth < 60.0) {
    // Corals grow in heads and banks with sand in the channels between, less so in deeper water.
    let heads = detailAt(vec3f(world / 128.0, 0.2), footprint);
    let banks = detailAt(vec3f(world / 1024.0, 0.6), footprint * 0.125);
    let coral = smoothstep(0.52, 0.72, banks.r * 0.75 + heads.r * 0.45) * smoothstep(0.6, 1.8, depth) * falloff(9.0, 22.0, depth);
    let path = max(depth - 1.8 * coral * heads.r, 0.2) * (1.0 + 1.0 / max(cosView, 0.4));
    let reef = mix(vec3f(0.05, 0.05, 0.025), vec3f(0.2, 0.15, 0.08), heads.b) * (0.4 + heads.r);
    let bottom = mix(SAND * WET * mix(0.6, 1.0, smoothstep(0.35, 0.6, gusts.a)), reef, coral);
    let lit = sunlight * max(frame.light.y, 0.0) / PI * caustics(world, depth, footprint) + around * open;
    body += bottom * lit * exp(-path * vec3f(0.42, 0.06, 0.03));
  }

  var water = mix(body, sky, fresnel) + sunlight * glint;
  if (frame.night > 0.0) {
    if (frame.flash.w > 0.0) {
      // The whole cloud around the flash glows.
      let toFlash = frame.flash.xyz - p;
      let blur = 1.2e5 / dot(toFlash, toFlash);
      water += flashLight(p) * glitter(view, normalize(toFlash), wave.slope, heading, variance + blur, cosView);
    }
    let toFlame = trail[0].position - aircraftForward() * 9.0 - p;
    let square = dot(toFlame, toFlame) + 9.0;
    if (square < 2e6) {
      // Strobes sit at the ends of the wings, not where the flame is, and up close would burn a hole into the picture.
      water += aircraftGlow(strobe() * square / (square + 20000.0)) / square * glitter(view, toFlame / sqrt(square), wave.slope, heading, variance + 0.002, cosView);
    }
  }
  let covered = mix(water, (downwelling + lamps) * mix(0.7, 0.3 + 0.55 * crest, gale), min(max(max(flecks, spume), laid), 0.92));
  if (frame.night == 0.0) { return behindMist(covered, p, misty, sunlight); }
  let glow = frame.night * plankton(world, wave.fold, stirred, max(footprint, 0.3 * length(along)), gusts);
  return behindMist(covered + glow, p, misty, sunlight);
}
