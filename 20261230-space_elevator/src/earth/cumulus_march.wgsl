// A ray through the clouds of cumulus.wgsl. Lengths in metres.

const KNOB_PERIOD = 512.0;
/// How far knobs of about 100 m stand out.
const KNOBS = 84.0;

struct Puff {
  density: f32,
  // Distance that is certainly free of cloud.
  gap: f32,
  // How far below the surface, and whether that bulges out (positive) or folds in, for billows and knobs.
  depth: f32,
  relief: vec2f,
}

/// See clearance.wgsl. It is so small that it always stays in the cache, unlike the volumes.
var cumulusClear: texture_3d<f32>;

/// Metres around a point that are certainly free of clouds, as far as the volumes reach.
fn clearAround(c: vec3f) -> f32 {
  let grid = vec3i(textureDimensions(cumulusClear));
  let cell = vec3i(floor(c.xzy / CLEAR_CELL + vec3f(0.5, 0.5, 0.0) * f32(grid.x)));
  let squared = textureLoad(cumulusClear, clamp(cell, vec3i(0), grid - 1), 0).r;
  return min(clearCells(squared, 1.74) * CLEAR_CELL, CUMULUS_REACH - max(abs(c.x), abs(c.z)));
}

fn noiseLod(footprint: f32, period: f32) -> f32 { return log2(max(footprint * 256.0 / period, 1.0)); }

/// `climb` is how much a ray rises on its way, for rays that pass below the clouds.
fn puffAt(c: vec3f, level: i32, footprint: f32, climb: f32) -> Puff {
  var levels = CUMULUS_LEVELS;
  var field = textureSampleLevel(cumulusField, linearClamp, cumulusAt(c, level), 0.0) * CUMULUS_RANGE * cumulusScale(level)
    + CUMULUS_LEAST * cumulusScale(level);
  // Below the lowest slice, heights go on.
  field.a += min(c.y - LOWEST_SLICE * levels[level].x * 1000.0, 0.0);
  // Bases are nearly level, so that a ray below them that hardly climbs has far to go.
  let outside = max(field.r - KNOBS * 0.6, (-field.a - 170.0) / min(max(climb, 0.0) + 0.12, 1.0));
  if (outside > 0.0) { return Puff(0.0, outside + 8.0, 0.0, vec2f(0.0)); }

  let shape = textureSampleLevel(shapeNoise, linearRepeat, c / 4096.0, noiseLod(footprint, 4096.0));
  let billow = cumulusRelief(shape, field.b);
  var d = field.r + field.b * (0.54 - billow);
  let free = d - KNOBS * 0.6;
  // Billows make the surface come nearer faster than one moves.
  if (free > 0.0) { return Puff(0.0, free / (1.0 + field.b / 450.0) + 8.0, 0.0, vec2f(0.0)); }

  let warp = (shape.gab - 0.5) * 90.0;
  let knobs = textureSampleLevel(detailNoise, linearRepeat, (c + warp) / KNOB_PERIOD, noiseLod(footprint, KNOB_PERIOD));
  // Crowns boil into knobs. Bases, lee sides and whatever dissolves shred into wisps.
  let boil = smoothstep(20.0, 70.0, field.b);
  let crisp = boil * smoothstep(-10.0, 90.0, field.a);
  let scale = mix(1.45, 1.0, boil);
  var relief = scale * (mix(knobs.g * 0.8, knobs.r, crisp) - 0.45);
  var fold = relief;
  let depth = KNOBS * relief - d;
  if (footprint < 7.0 && depth > -15.0 && depth < 60.0) {
    let crumbs = textureSampleLevel(detailNoise, linearRepeat, (c + warp * 0.3).zxy / 128.0, noiseLod(footprint, 128.0));
    let near = falloff(3.0, 7.0, footprint);
    let bump = near * (mix(crumbs.g * 0.8, crumbs.r, crisp) - 0.45);
    relief += 0.3 * scale * bump;
    fold += 0.6 * bump;
  }
  // Bases are flat but ragged, and flanks curve in towards them.
  let under = -field.a - mix(110.0, 85.0, boil) * relief + 190.0 * (shape.g - 0.45) + 90.0 * (shape.a - 0.5);
  d = roundedMax(d - KNOBS * relief, under, clamp(field.b * 2.2, 60.0, 620.0));
  let softness = mix(20.0, 6.0, crisp) + footprint;
  let core = (0.8 + 0.2 * smoothstep(0.0, 260.0, -d)) * mix(0.35, 1.0, smoothstep(10.0, 60.0, field.b));
  return Puff(smoothstep(0.0, 1.0, -d / softness) * core, max(d * 0.75, 0.0), max(-d, 0.0), vec2f(billow, fold));
}

/// Light in a cloud, from the volume and a few looks at the surface nearby.
fn cumulusLit(dir: vec3f, n: vec3f, c: vec3f, level: i32, puff: Puff, footprint: f32, noise: f32, seen: f32) -> vec3f {
  let height = (c.y + CUMULUS_FLOOR) * 1e-3;
  let sunCosine = dot(n, frame.sun);
  let moonlit = sunCosine < -0.24;
  let key = select(frame.sun, frame.moon, moonlit);
  let local = localDirection(n, key);
  let towards = normalize(vec3f(local.x, max(local.y, 0.05), local.z));
  let scale = max(1.0, 0.12 * footprint) * mix(1.0, 3.0, f32(level) * 0.5);
  var near = 0.0;
  var start = 0.0;
  var ends = array(24.0, 90.0, 230.0);
  // Deep inside, only the volume matters, and it matters less how much is in front.
  let looks = select(select(3, 2, puff.depth > 90.0), 1, seen < 0.5);
  for (var i = 0; i < looks; i++) {
    let end = scale * ends[i];
    let t = mix(start, end, 0.25 + 0.5 * noise);
    near += puffAt(c + towards * t, level, footprint + (end - start) * 0.3, 1.0).density * (end - start);
    start = end;
  }
  near *= CUMULUS_EXTINCTION;
  let around = cumulusLightAt(c + towards * start, 0.0);
  let depth = near + around.r;

  let sky = skyLight(height, sunCosine);
  let mu = dot(dir, key);
  let lobe = mix(henyeyGreenstein(mu, 0.55), henyeyGreenstein(mu, 0.88), 0.25);
  let lining = 1.4 * henyeyGreenstein(mu, 0.78);
  let many = (1.75 * exp(-0.13 * depth) + 1.35 * exp(-0.03 * depth) + 0.55 * exp(-0.006 * depth)) / (4.0 * PI);
  // Sides that are turned away, and creases, are darker than all this scattering would have them.
  let facing = mix(1.12 / ((1.0 + 0.2 * near) * (1.0 + 0.01 * depth)), 0.85, smoothstep(60.0, 190.0, puff.depth));
  let direct = lobe * exp(-depth) + lining * exp(-0.18 * depth) + many * facing;

  var light = vec3f(0.0);
  if (moonlit) {
    light = frame.moonlight * MOON_TINT * lightThrough(height, dot(n, frame.moon)) * direct;
  } else {
    // A low sun is golden to the eye, not mustard.
    let through = lightThrough(height, sunCosine);
    light = frame.sunlight * mix(through, luminance(through) * vec3f(1.16, 0.96, 0.84), 0.34) * direct;
    // Before sunrise, the glow of the horizon: rose and gold on the crowns, slate further down.
    let dawn = smoothstep(0.02, -0.03, sunCosine) * smoothstep(-0.24, -0.16, sunCosine);
    let rose = mix(vec3f(0.65, 0.55, 0.62), vec3f(6.2, 2.35, 1.35), smoothstep(1.1, 6.0, height + 0.8 * puff.relief.x));
    light += dawn * frame.sunlight * sky * rose * (direct + 0.05 * smoothstep(1.5, 6.0, height) * exp(-0.1 * around.g));
  }
  let here = cumulusLightAt(c, 0.0);
  let open = 1.0 / (1.0 + 0.16 * here.g);
  let below = 1.0 / (1.0 + 0.16 * here.b);
  let night = frame.moonlight * MOON_TINT * skyLight(height, dot(n, frame.moon)) + frame.sunlight * vec3f(0.6, 0.8, 1.2) * 2e-10;
  // Moonlight seeps through from all sides.
  let fill = frame.moonlight * MOON_TINT * vec3f(0.8, 1.0, 1.25) * 0.05 * smoothstep(-0.05, -0.2, sunCosine) * smoothstep(-0.05, 0.1, dot(n, frame.moon));
  let skylight = (frame.sunlight * sky + night + fill) / PI;
  // In the twilight, all light comes from the whole dome. However thick a cloud is, its flanks see half of that, and
  // give most of it back: slate blue, violet where the glow of the horizon joins in, and dark only in folds and
  // towards the base.
  let twilight = smoothstep(0.08, -0.03, sunCosine) * smoothstep(-0.24, -0.16, sunCosine);
  if (twilight > 0.0) {
    let fold = clamp(0.95 + 3.4 * puff.relief.x + 1.2 * puff.relief.y, 0.08, 2.0);
    let depths = exp(-0.012 * puff.depth) * mix(0.22, 1.0, smoothstep(250.0, 2200.0, c.y)) * fold;
    let warm = 0.5 + 0.5 * dot(normalize(vec2f(towards.x, towards.z)), -normalize(localDirection(n, dir).xz + vec2f(1e-4, 0.0)));
    // No sun reaches them yet, but the arch of the twilight does, the more the higher they are: with the sun 9° down, a
    // flank at 8 km gets pink light from there that is stronger than all the blue from above.
    let crown = smoothstep(1500.0, 3600.0, c.y) * smoothstep(-0.05, 0.25, puff.relief.x + 0.4 * puff.relief.y + 0.25 * warm - 0.05);
    light += twilight * skylight * depths * (mix(vec3f(0.56, 0.61, 0.76), vec3f(1.35, 0.82, 0.68), 0.8 * warm) + crown * vec3f(1.5, 0.45, 0.4));
  }
  let sea = skylight * vec3f(0.16, 0.2, 0.24) + frame.sunlight * lightThrough(0.0, sunCosine) * max(sunCosine, 0.0) * vec3f(0.035, 0.045, 0.055) / PI;
  light += mix(0.62, 1.0, smoothstep(0.35, 0.05, sunCosine)) * (1.0 - 0.35 * twilight) * skylight * open + 0.8 * sea * below;
  return light * clamp(1.0 + 1.15 * puff.relief.x + 0.75 * puff.relief.y, 0.35, 1.25);
}

/// Where a ray is in the volumes at a distance in metres.
fn cumulusPlace(dir: vec3f, path: Path, t: f32) -> vec3f {
  let q = planeAt(zenithPoint(dir, t * 1e-3)) * 1000.0;
  return vec3f(q.x, heightAlong(path, dir, t * 1e-3) * 1000.0 - CUMULUS_FLOOR, q.y);
}

/// What is left to do once a ray has come to a distance in metres. Returns that in kilometres.
fn finishCumulus(clouds: ptr<function, Clouds>, weights: ptr<function, f32>, t: f32) -> f32 {
  if ((*clouds).through < 0.075 && *weights > 0.5) {
    // Whatever the ray would still have met looks like the rest.
    (*clouds).light /= 1.0 - (*clouds).through;
    (*clouds).distance /= 1.0 - (*clouds).through;
    *weights /= 1.0 - (*clouds).through;
    (*clouds).through = 0.0;
  }
  return t * 1e-3;
}

/// Adds the clouds around the anchor to what is seen, and returns the distance in kilometres at which the ray has
/// left them.
fn marchCumulus(clouds: ptr<function, Clouds>, weights: ptr<function, f32>, dir: vec3f, path: Path, start: f32, end: f32, noise: f32) -> f32 {
  let share = cumulusShare();
  if (share == 0.0) { return start; }
  var t = start * 1e3;
  let last = end * 1e3;
  let panorama = frame.panorama > 0.5;
  let limit = select(150, 50, panorama);
  var i = 0;
  // Pixels next to each other are computed in step. So that they also do the same, all look for a cloud first, and only
  // then go through it: light takes far longer than a step through clear air.
  while (i < limit && t < last && (*clouds).through >= 0.055) {
    var c = vec3f(0.0);
    var level = 0;
    var puff = Puff(0.0, 0.0, 0.0, vec2f(0.0));
    // The last step through clear air, and where it began.
    var strode = 0.0;
    var before = vec3f(0.0);
    for (; i < limit && t < last; i++) {
      c = cumulusPlace(dir, path, t);
      if (max(abs(c.x), abs(c.z)) > CUMULUS_REACH) { return finishCumulus(clouds, weights, t); }
      if (c.y > 13900.0) {
        t += max((c.y - 13900.0) / max(-dot(dir, frame.zenith), 0.05), 50.0);
        continue;
      }
      let clear = clearAround(c);
      if (clear > 250.0) {
        t += clear;
        strode = 0.0;
        continue;
      }
      let footprint = t * frame.pixelAngle;
      level = cumulusLevel(c, noise);
      puff = puffAt(c, level, footprint, cosineAlong(dir, t * 1e-3, 1.0, dir));
      if (puff.density >= 0.001) { break; }
      // Rays that keep grazing clouds take ever wider steps, but not where a skipped billow would show. Each has steps of
      // its own, or thin shreds that some of them miss would turn into a grid of dots.
      let wider = clamp(f32(i) / 24.0 - 1.0, 0.0, 0.3 * footprint) * (0.3 + 0.7 * noise);
      strode = puff.gap * (1.0 + wider) + 7.0 + 6.0 * footprint;
      t += strode;
      before = c;
    }
    if (puff.density < 0.001) { break; }
    if (strode > 0.0) {
      // Back to where the cloud begins, or its light would be that of its inside.
      let halfway = mix(before, c, 0.5);
      let there = puffAt(halfway, level, t * frame.pixelAngle, 1.0);
      if (there.density >= 0.001) {
        puff = there;
        c = halfway;
        t -= 0.5 * strode;
      }
    }

    var lit = vec3f(0.0);
    var first = 0.3 + noise;
    for (var inside = 0; i < limit && t < last; inside++) {
      let footprint = t * frame.pixelAngle;
      // Two samples can share their light.
      if (inside % 2 == 0) {
        let n = normalize(zenithPoint(dir, t * 1e-3) + vec3f(0.0, EARTH_KM, 0.0));
        lit = cumulusLit(dir, n, c, level, puff, footprint, noise, (*clouds).through);
      }
      let stride = first * (12.0 + footprint * 2.1) * (1.0 + 4.5 * (1.0 - (*clouds).through)) * select(1.0, 3.0, panorama);
      first = 1.0;
      let absorbed = (*clouds).through * (1.0 - exp(-share * puff.density * CUMULUS_EXTINCTION * stride));
      (*clouds).light += absorbed * lit;
      (*clouds).distance += absorbed * t * 1e-3;
      *weights += absorbed;
      (*clouds).through -= absorbed;
      t += stride;
      i++;
      if ((*clouds).through < 0.055) { break; }
      c = cumulusPlace(dir, path, t);
      if (max(abs(c.x), abs(c.z)) > CUMULUS_REACH) { break; }
      level = cumulusLevel(c, noise);
      puff = puffAt(c, level, t * frame.pixelAngle, 1.0);
      if (puff.density < 0.001) { break; }
    }
  }
  return finishCumulus(clouds, weights, t);
}
