// Clouds, from any height: a ray marched through the weather map, whose steps, noise and light get coarser with
// what a pixel covers. Lengths in kilometres. Points are (east, up, north) on the plane of the maps.

var shapeNoise: texture_3d<f32>;
var detailNoise: texture_3d<f32>;

const CLOUD_BASE = 0.62;
const CLOUD_TOP = 15.5;
/// Optical depth per kilometre in the densest parts.
const CLOUD_EXTINCTION = 42.0;

/// The level of a noise, 128 texels to a period, that has no detail finer than a footprint.
fn noiseLevel(period: f32, footprint: f32) -> f32 { return log2(max(footprint * 128.0 / period, 1.0)); }

struct Clouds {
  light: vec3f,
  through: f32,
  // Mean distance of what is seen of them.
  distance: f32,
}

/// How high low clouds rise above their base: heaps the more, the more there are of them.
fn heapHeight(w: vec4f) -> f32 { return mix(0.4 + 2.0 * w.r * w.r, 0.5, w.a); }

/// Clusters of clouds, which also hide that the finer noise repeats.
fn groupAt(q: vec2f, footprint: f32) -> vec4f {
  let at = vec3f(q.x * 0.96 - q.y * 0.28, 17.0, q.y * 0.96 + q.x * 0.28) / 53.0;
  return textureSampleLevel(shapeNoise, linearRepeat, at, max(log2(footprint * 2.4), 3.0));
}

/// How far in kilometres the last point that `cloudDensity` looked at was from any cloud, at least.
var<private> clearance: f32;

/// Density from 0 to 1 at a point, given the weather there.
fn cloudDensity(p: vec3f, w: vec4f, group: vec4f, footprint: f32, fine: bool) -> f32 {
  clearance = 0.0;
  let h = p.y;
  let top = w.g * HIGHEST_CLOUD;
  // Tops of heaps grow with how many there are; sheets are shallow.
  let thickness = heapHeight(w);
  let level = (h - CLOUD_BASE) / thickness;
  if ((w.r < 0.02 || level > 1.35) && h > top + 1.2) { return 0.0; }
  var blurred = smoothstep(0.3, 1.15, footprint);
  let moved = p + vec3f(group.r - 0.55, 0.0, group.a - 0.5) * 4.0;
  let lod = log2(max(footprint * 128.0 / 5.3, 1.0));
  let shape = textureSampleLevel(shapeNoise, linearRepeat, vec3f(moved.x, h * 0.95, moved.z) / 5.3, lod);
  let base = smoothstep(CLOUD_BASE - 0.02, CLOUD_BASE + 0.06, h);

  // How far inside the clouds the point is, about 0.7 per kilometre: heaps and sheets, which thin out upwards, and
  // columns and fronts, which are solid up to a height that billows.
  var margin = -1.0;
  var mist = 0.0;
  if (level < 1.35 && w.r > 0.03) {
    let n = mix(shape.r * 0.72 + shape.b * 0.28, shape.g * 0.3 + shape.r * 0.5 + shape.b * 0.2, w.a);
    // What the noise exceeds in as much of the space as clouds are to cover.
    let bar = 0.56 + 0.095 * log((1.02 - w.r) / w.r) - (group.g - 0.5) * 0.2 + 0.2 * smoothstep(0.16, 0.03, w.r);
    margin = n - bar - 0.26 * sq(max(level, 0.0)) * (1.0 - 0.85 * w.a);
    // The optical depth that lets the same light through as heaps with gaps between.
    mist = -log(1.0 - 0.95 * w.r) * smoothstep(1.2, 0.5, level) / (CLOUD_EXTINCTION * 0.75 * thickness) * mix(0.55, 1.0, w.a) * (0.4 + 1.2 * group.g);
  }
  if (top > 0.62) {
    let swell = (shape.r - 0.6) * 3.6 + (shape.b - 0.55) * 1.6 + (group.b - 0.55) * 2.0;
    let rise = top + min(swell, 1.1) * min(0.05 + top * 0.15 + 0.035 * top * top, 2.6) * (1.0 - 0.55 * w.a) * (1.0 - 0.35 * blurred) * (1.0 - 0.8 * smoothstep(0.1, 0.4, footprint) * smoothstep(5.0, 9.0, top));
    let own = (rise - h) * 0.22 - 0.3 * falloff(0.62, 1.1, top);
    if (own > margin) {
      margin = own;
      blurred = smoothstep(2.0, 7.0, footprint);
    }
    mist = max(mist, smoothstep(0.0, 1.8, rise - h) * (0.004 + 0.075 * sq(top / 14.0)) * smoothstep(0.62, 1.4, top));
  }
  clearance = clamp((-margin - 0.15) * 1.3, 0.0, 1.2);
  if (fine && margin > -0.17 && margin < 0.3 && footprint < 0.12) {
    // Cauliflower at the tops, wisps at the bottom.
    let d = textureSampleLevel(detailNoise, linearRepeat, vec3f(p.x, h, p.z) / 2.1 + shape.a * 0.1, log2(max(footprint * 130.0, 2.0)));
    var bumps = (0.56 - d.r) * 0.17;
    if (footprint < 0.012) {
      let e = textureSampleLevel(detailNoise, linearRepeat, vec3f(p.z, h, p.x) / 0.43, log2(max(footprint * 298.0, 2.0)));
      bumps += (0.6 - e.r) * 0.05 * smoothstep(0.012, 0.004, footprint);
    }
    margin -= mix(d.g * 0.05, bumps, smoothstep(0.0, 0.3, level)) * smoothstep(0.12, 0.06, footprint) * (1.0 - 0.85 * w.a);
  }
  let near = smoothstep(0.0, mix(0.07, 0.24, w.a) + 0.16 * smoothstep(1.0, 3.0, footprint), margin) * mix(0.55, 1.0, smoothstep(0.0, 0.35, margin));
  return mix(near, mist, blurred) * base;
}

/// Optical depth of the clouds towards the light.
fn depthTowards(p: vec3f, towards: vec3f, group: vec4f, footprint: f32, noise: f32) -> f32 {
  var depth = 0.0;
  var before = 0.0;
  // As far as it takes to leave the clouds, if that is not too far.
  let reach = clamp((CLOUD_TOP - p.y) / max(towards.y, 0.05), 3.0, 40.0);
  let first = min(max(0.09, 0.4 * footprint), reach);
  for (var i = 0; i < 4; i++) {
    let next = first * pow(reach / first, f32(i) / 3.0);
    let t = mix(before, next, 0.3 + 0.5 * noise);
    let q = p + towards * t;
    let size = max(footprint, 0.35 * (next - before));
    // The Earth curves away below.
    let above = vec3f(q.x, q.y + t * t / (2.0 * EARTH_KM), q.z);
    let w = weatherAt(q.xz, size);
    depth += cloudDensity(above, w, group, size, false) * (next - before);
    before = next;
  }
  return depth * CLOUD_EXTINCTION;
}

/// Light that droplets scatter towards the eye, per unit of illuminance, after one bounce and after many.
fn dropletScattering(cosine: f32, depth: f32) -> f32 {
  let forward = mix(henyeyGreenstein(cosine, 0.55), henyeyGreenstein(cosine, 0.88), 0.35);
  let soft = henyeyGreenstein(cosine, 0.35);
  return forward * exp(-depth) * 0.9 + soft * 1.1 * exp(-0.28 * depth) + (1.35 * exp(-0.085 * depth) + 0.85 * exp(-0.02 * depth)) / (4.0 * PI);
}

/// East, up and north on the plane of the maps, for a direction at a place on the sphere.
fn localDirection(n: vec3f, d: vec3f) -> vec3f {
  let across = length(n.xz);
  if (across < 1e-5) { return vec3f(d.x, d.y, -d.z); }
  // Away from the anchor, and at a right angle to that.
  let e = vec2f(n.x, -n.z) / across;
  let away = dot(d, vec3f(e.x * n.y, -across, -e.y * n.y));
  let beside = dot(d, vec3f(-e.y, 0.0, -e.x));
  let level = e * away + vec2f(-e.y, e.x) * beside;
  return vec3f(level.x, dot(n, d), level.y);
}

/// A point along the ray, relative to the anchor.
fn zenithPoint(dir: vec3f, t: f32) -> vec3f { return dir * t - frame.origin * 1e-3; }

/// Radiance that droplets at a point send towards the camera.
fn lightInCloud(dir: vec3f, p: vec3f, at: vec3f, w: vec4f, group: vec4f, footprint: f32, noise: f32) -> vec3f {
  let n = normalize(p + vec3f(0.0, EARTH_KM, 0.0));
  let h = at.y;
  let sunCosine = dot(n, frame.sun);
  // How deep inside, for light from all around.
  let above = max(max(w.g * HIGHEST_CLOUD, CLOUD_BASE + heapHeight(w)) - h, 0.0);
  let openness = exp(-above * 1.1) * 0.7 + 0.3;
  let sky = skyLight(h, sunCosine);
  let bounce = 0.05 * max(sunCosine, 0.0) + 0.12 * sky;
  // Sides are darker than crowns.
  let crown = mix(0.62, 1.04, saturate((h - CLOUD_BASE) / max(above + h - CLOUD_BASE, 0.3)));
  var light = frame.sunlight * (sky * openness + bounce * (1.0 - 0.6 * openness)) * 0.27;
  let direct = lightThrough(h, sunCosine);
  if (direct.r > 0.0) {
    let depth = depthTowards(at, localDirection(n, frame.sun), group, footprint, noise);
    // A cloud that fills whole pixels is a plain, and gets less light from a low sun.
    // And light falls through where it is thin: a cloud 350 m deep is half as bright as the brightest.
    let body = above + h - CLOUD_BASE;
    let thin = mix(1.0, body / (body + 0.55 + 1.3 * (1.0 - group.b)), smoothstep(0.08, 0.5, footprint));
    let flat = thin * mix(1.0, saturate(1.15 * sunCosine + 0.1), smoothstep(0.5, 3.0, footprint));
    let stormy = smoothstep(6.0, 10.0, w.g * HIGHEST_CLOUD) * smoothstep(0.06, 0.25, footprint) * falloff(5.0, 14.0, footprint);
    let relief = mix(1.0, 0.88 * select(1.0, stormRelief(at.xz, localDirection(n, frame.sun), footprint), stormy > 0.0), stormy);
    light += relief * crown * frame.sunlight * direct * flat * dropletScattering(dot(dir, frame.sun), depth);
  }
  let dawn = smoothstep(0.03, 0.0, direct.r) * smoothstep(-0.24, -0.18, sunCosine);
  if (dawn > 0.0) {
    // Before sunrise, the glow along the horizon is what models them.
    let glow = normalize(frame.sun - n * (sunCosine - 0.12));
    let depth = depthTowards(at, localDirection(n, glow), group, footprint, noise);
    light += dawn * frame.sunlight * sky * vec3f(1.35, 0.8, 0.5) * dropletScattering(dot(dir, glow), depth);
  }
  // In the twilight, flanks are lit by the open half of the sky, and high crowns by its rose, as in cumulus_march.wgsl.
  let twilight = smoothstep(0.08, -0.03, sunCosine) * smoothstep(-0.24, -0.16, sunCosine);
  light += twilight * frame.sunlight * sky * (vec3f(0.08, 0.085, 0.1) + smoothstep(2.5, 8.0, h) * vec3f(0.62, 0.22, 0.2));
  if (sunCosine < 0.0) {
    let up = dot(n, frame.moon);
    let moonlight = frame.moonlight * MOON_TINT;
    if (up > 0.0 && dawn < 0.5) {
      let depth = depthTowards(at, localDirection(n, frame.moon), group, footprint, noise);
      light += (1.0 - 2.0 * dawn) * moonlight * lightThrough(h, up) * dropletScattering(dot(dir, frame.moon), depth);
    }
    light += moonlight * skyLight(h, up) * 0.2 + frame.sunlight * vec3f(0.6, 0.8, 1.2) * 4e-11;
    if (w.g > 0.3) { light += lightning(at.xz, h, w.g * HIGHEST_CLOUD); }
  }
  return light;
}

/// Clouds with a height, see planet.wgsl for those from far out.
fn marchClouds(dir: vec3f, path: Path, noise: f32) -> Clouds {
  let altitude = frame.altitude * 1e-3;
  var clouds = Clouds(vec3f(0.0), 1.0, 0.0);
  let top = intersectShell(dir, CLOUD_TOP * 1e3) * 1e-3;
  let bottom = intersectShell(dir, CLOUD_BASE * 1e3) * 1e-3;
  if (top.y <= 0.0) { return clouds; }
  var t = max(top.x, 0.0);
  var end = top.y;
  if (altitude < CLOUD_BASE) { t = bottom.y; } else if (bottom.x > 0.0) { end = bottom.x; }
  if (path.hits) { end = min(end, path.end); }
  end = min(end, t + 900.0);
  if (end <= t) { return clouds; }

  // Cirrus in front.
  let veil = intersectShell(dir, CIRRUS_KM * 1e3) * 1e-3;
  var weights = 0.0;
  if (altitude > CIRRUS_KM && veil.x > 0.0) {
    let c = cirrusAt(dir, veil.x, path);
    clouds = Clouds(c.rgb, c.a, (1.0 - c.a) * veil.x);
    weights = 1.0 - c.a;
  }

  t = marchCumulus(&clouds, &weights, dir, path, t, end, noise);

  let fleeced = fleeceShare(t, cosineAlong(dir, t, 1.0, frame.sun));
  var light = vec3f(0.0);
  let steps = select(90, 20, frame.panorama > 0.5);
  // Level rays must not step over whole clouds.
  let level = falloff(10.0, 40.0, altitude) * f32(frame.panorama < 0.5);
  // The length of the last stride through clear air, up to where it was clear, and steps since a cloud began.
  var strode = 0.0;
  var met = 0.0;
  var clear = t;
  var inside = 0;
  for (var i = 0; i < steps; i++) {
    if (t > end || clouds.through < 0.025) { break; }
    let height = heightAlong(path, dir, t);
    let slope = max(abs(cosineAlong(dir, t, height, dir)), 0.03);
    let detail = select(0.75, mix(0.17, 0.32, smoothstep(30.0, 400.0, t)), height < 3.2);
    var dt = min(max(0.05, mix(0.027, 0.007, level) * t), detail / slope);
    if (frame.panorama > 0.5) { dt = max(dt, 3.0 * detail); }
    // Short steps at the surface, where all the shading is decided, and longer ones further in.
    if (inside > 0) { dt = min(dt, max(0.05, 2.0 * t * frame.pixelAngle) * exp2(0.7 * f32(inside - 1))); }
    // Somewhere within the step, another place in each image.
    let s = t + dt * noise;
    let p = zenithPoint(dir, s);
    let q = planeAt(p);
    let h = heightAlong(path, dir, s);
    let footprint = s * frame.pixelAngle;
    var w = weatherAt(q, footprint / max(slope, 0.25));
    // fleece.wgsl has the small ones that are far away.
    w = mix(thinOut(w, 1.0 - fleeced), w, w.a);
    // Through clear air in strides, and right down to where the first cloud may be.
    let crown = max(w.g * HIGHEST_CLOUD * 1.3 + 0.8, select(0.0, CLOUD_BASE + 1.35 * heapHeight(w), w.r > 0.02));
    if (h > crown || (w.r < 0.02 && w.g < 0.037)) {
      let stride = min(0.4 + mix(0.06, 0.017, level) * t, select(1.6, 0.8, h < 2.4) * detail / slope);
      let drop = select(0.0, 0.7 * (h - 9.0) / slope, h > 9.0 && w.g < 0.037);
      // Not over what a stride has just led into.
      strode = select(max(max(dt, stride), min(drop, 4.0 + 0.05 * t)), dt, t < met);
      inside = 0;
      // In one step where nothing is far around, less what a smaller image of the map blurs.
      var free = clearAt(q, h > CLEAR_ABOVE) - 2.0 * footprint / max(slope, 0.25) - strode;
      if (h > CLEAR_ABOVE && cosineAlong(dir, s, h, dir) < 0.0) { free = min(free, (h - CLEAR_ABOVE) / slope); }
      if (free > 2.0 * strode) {
        t = s + free;
        clear = t;
        strode = 0.0;
        continue;
      }
      clear = t;
      t += strode;
      continue;
    }
    if (strode > 1.5 * dt) {
      // Back to where the cloud may have begun.
      met = t;
      t -= strode - dt;
      strode = 0.0;
      continue;
    }
    let at = vec3f(q.x, h, q.y);
    let group = groupAt(q, footprint);
    let density = cloudDensity(at, w, group, footprint, true);
    let gap = clearance;
    if (density <= 0.003) {
      clear = s;
      inside = 0;
      dt = max(dt, dt * noise + gap * (1.0 + mix(0.04, 0.0, level) * t));
    } else if (inside == 0 && s > clear + 0.02 && frame.panorama < 0.5) {
      // Find where it begins.
      var far = s;
      for (var k = 0; k < 4; k++) {
        let middle = 0.5 * (clear + far);
        let m = planeAt(zenithPoint(dir, middle));
        let there = cloudDensity(vec3f(m.x, heightAlong(path, dir, middle), m.y), weatherAt(m, footprint / max(slope, 0.25)), group, footprint, true);
        if (there > 0.003) { far = middle; } else { clear = middle; }
      }
      t = clear;
      inside = 1;
      continue;
    }
    if (density > 0.003) {
      let passed = exp(-density * CLOUD_EXTINCTION * dt);
      // Deeper inside, light hardly changes from one step to the next.
      if (inside < 4 || inside % 2 == 0) { light = lightInCloud(dir, p, at, w, group, footprint, noise); }
      let share = clouds.through * (1.0 - passed);
      clouds.light += share * light;
      clouds.distance += share * s;
      weights += share;
      clouds.through *= passed;
      inside++;
    }
    t += dt;
  }
  // What little would shine through may be a horizon that is far brighter.
  let solid = inside > 2 && t < end && clouds.through < 0.6;
  let rest = select(clouds.through * smoothstep(0.02, 0.06, clouds.through), 0.0, solid);
  if (rest < clouds.through) { clouds.light *= (1.0 - rest) / (1.0 - clouds.through); }
  clouds.through = rest;
  if (altitude <= CIRRUS_KM && veil.y > 0.0 && !path.hits && clouds.through > 0.0) {
    let c = cirrusAt(dir, veil.y, path);
    clouds.light += clouds.through * c.rgb;
    clouds.distance += clouds.through * (1.0 - c.a) * min(veil.y, 300.0);
    weights += clouds.through * (1.0 - c.a);
    clouds.through *= c.a;
  }
  clouds.distance /= max(weights, 1e-4);
  // From the sea, the feet of distant clouds are lost in haze, and only their crowns stand clear.
  let haze = falloff(0.5, 3.0, altitude) * max(clouds.distance - 32.0, 0.0) * 0.02 * exp(-max(heightAlong(path, dir, clouds.distance), 0.0) / 1.7);
  let lost = 1.0 - exp(-haze);
  clouds.light *= 1.0 - lost;
  clouds.through = mix(clouds.through, 1.0, lost);
  return clouds;
}

/// Share of the light that clouds let through to a place on the ground.
fn cloudShade(q: vec2f, towards: vec3f, footprint: f32, fleeced: f32, noise: f32) -> f32 {
  if (towards.y <= 0.0) { return 1.0; }
  let slant = max(towards.y, 0.06);
  var depth = 0.0;
  let near = cumulusShare();
  if (near > 0.0 && max(abs(q.x), abs(q.y)) < 50.0) {
    // Spread at random, or the voxels would show.
    let voxel = 0.012 * max(max(abs(q.x), abs(q.y)), 6.0) * 1000.0;
    let turn = noise * 40.0;
    let away = 1000.0 * q + 140.0 * towards.xz / slant + voxel * sqrt(fract(noise * 7.0)) * vec2f(cos(turn), sin(turn));
    return mix(1.0, cumulusShade(cumulusLightAt(vec3f(away.x, 140.0, away.y), noise).r), near);
  }
  var heights = array(0.95, 1.7, 5.0, 10.0);
  var spans = array(0.7, 1.1, 5.0, 5.0);
  for (var i = 0; i < 4; i++) {
    let h = heights[i] + (noise - 0.5) * spans[i] * 0.2;
    let at = q + towards.xz / slant * h;
    let size = max(footprint, 0.12 * f32(i + 1));
    let w = weatherAt(at, size);
    depth += cloudDensity(vec3f(at.x, h, at.y), mix(thinOut(w, 1.0 - fleeced), w, w.a), groupAt(at, size), size, false) * spans[i];
  }
  // Much of what clouds scatter still comes down.
  let t = depth * CLOUD_EXTINCTION / slant;
  return 0.25 * exp(-0.12 * t) + 0.75 * exp(-min(t, 60.0) * 0.8);
}
