// Weather and optical phenomena that are cheap enough to evaluate in closed form or a few steps.

struct Shaft {
  // Middle of the rain below one cloud, where it leaves the cloud: xz relative to the camera, y
  // above the sea.
  centre: vec3f,
  radius: f32,
  // 0 to 1.
  density: f32,
}

struct Channel {
  start: vec3f,
  brightness: f32,
  end: vec3f,
}

struct Phenomena {
  shafts: array<Shaft, MAX_SHAFTS>,
  // Lightning below the clouds, relative to the camera, and a sphere around it.
  bolt: array<Channel, BOLT_SEGMENTS>,
  boltBound: vec4f,
  // No rain is closer than this, in metres.
  clear: f32,
  // Nor does any begin above this altitude.
  ceiling: f32,
  shaftCount: u32,
  spoutCount: u32,
  boltCount: u32,
  // The aircraft, for its shadow.
  jet: u32,
  right: vec3f,
  forward: vec3f,
  offset: vec3f,
  spouts: array<Spout, MAX_SPOUTS>,
  // Around the camera: velocity of the drops as seen from there, how far they have come at it, and how
  // much rain and hail there is, 0 to 1.
  fall: vec3f,
  fallen: f32,
  rain: f32,
  hail: f32,
}

@group(0) @binding(72) var<uniform> phenomena: Phenomena;

// Extinction of the heaviest rain (1/m).
const RAIN_EXTINCTION = 0.003;

/// Angle in degrees between a view direction and the point opposite the sun.
fn antisolarAngle(dir: vec3f) -> f32 {
  return degrees(acos(clamp(-dot(dir, frame.light), -1.0, 1.0)));
}

/// Light that raindrops return at an angle from the antisolar point, per unit of illuminance:
/// both bows, the glow inside the first one and outside the second, and the dark band between them.
fn rainbow(angle: f32) -> vec3f {
  // Red is outermost in the primary and innermost in the secondary bow.
  let first = angle - vec3f(42.2, 41.55, 40.75);
  let second = angle - vec3f(50.9, 52.0, 53.3);
  let inside = select(vec3f(0.0), exp(first / 7.0), first < vec3f(0.0));
  let outside = select(vec3f(0.0), exp(-second / 9.0), second > vec3f(0.0));
  return 0.17 * exp(-first * first / 0.5) + 0.07 * inside
    + 0.06 * exp(-second * second / 1.5) + 0.02 * outside;
}

/// Radiance (rgb) and transmittance (a) of what lies in front of the clouds, and behind them.
struct Layers {
  front: vec4f,
  behind: vec4f,
}

fn rain(uv: vec2f, dir: vec3f, surface: f32, clouds: f32) -> Layers {
  var front = vec4f(0.0, 0.0, 0.0, 1.0);
  var behind = front;
  // Most rays leave the slab that rain falls in before they reach any.
  let ceiling = (phenomena.ceiling - frame.altitude) / dir.y;
  let above = frame.altitude > phenomena.ceiling;
  if (min(surface, select(1e9, ceiling, dir.y > 0.0)) < phenomena.clear
    || (above && (dir.y >= 0.0 || surface < ceiling))) {
    return Layers(front, behind);
  }
  // Drops trail behind the cloud as the wind slackens towards the sea.
  let lag = -frame.wind * 0.035;
  let along = dir.xz + lag * dir.y;
  let a = dot(along, along);
  let phase = 0.03 + 0.35 * henyeyGreenstein(dot(dir, frame.light), 0.75) + rainbow(antisolarAngle(dir));
  let sun = directLight(400.0) * phase;
  let shade = mix(ambient.ground, ambient.sky, 0.3) * 0.5;
  let hidden = belowTempest(tempestGloom(vec3f(0.0)));
  // Many hang behind one another below the great storm, and the light there is even.
  let steps = select(5, 2, frame.tempest.w > 0.0);
  for (var i = 0u; i < phenomena.shaftCount; i++) {
    let shaft = phenomena.shafts[i];
    let origin = -shaft.centre.xz - lag * (shaft.centre.y - frame.altitude);
    let miss = sq(origin.x * along.y - origin.y * along.x);
    let reach = sq(shaft.radius) * a;
    if (miss >= reach) { continue; }
    // Chord through the slanted cylinder, cut off by the cloud above and whatever is behind.
    let closest = -dot(origin, along) / a;
    let half = sqrt(reach - miss) / a;
    let roof = (shaft.centre.y - frame.altitude) / dir.y;
    let below = frame.altitude < shaft.centre.y;
    if (!below && dir.y >= 0.0) { continue; }
    let t0 = max(closest - half, select(max(roof, 0.0), 0.0, below));
    let exit = min(closest + half, select(1e9, roof, below && dir.y > 0.0));
    let t1 = min(exit, surface);
    if (t1 <= t0) { continue; }

    // Streaks hang on the sheet through the middle of the shaft, wherever the view ends.
    let sheet = clamp(closest, t0 + 150.0, max(exit, t0 + 150.0));
    let q = origin + along * sheet;
    let height = frame.altitude + dir.y * sheet;
    let fall = vec3f(q.x + shaft.centre.x, height * 0.06 + frame.time * 0.9, q.y + shaft.centre.z);
    let at = fall + vec3f(frame.cloudCamera.x, 0.0, frame.cloudCamera.y);
    let broad = textureSampleLevel(shapeTile, linearRepeat, at / 2048.0, 0.0);
    let fine = textureSampleLevel(shapeTile, linearRepeat, at.zyx / 1024.0, 0.0);
    let streaks = mix(1.0, smoothstep(0.25, 0.75, broad.g * 0.65 + fine.a * 0.35) * 1.8, 0.8);
    let flash = flashAt(dir * sheet) * 0.1 + LIGHTNING_COLOR * stormGlow(dir * sheet) * 0.5;
    var glow = shade;
    if (frame.tempest.w > 0.0) {
      // Light comes in under the edge of the great storm, and has met grey cloud and white foam on its way.
      glow *= underTempest(tempestGloom(dir * sheet)) / hidden * mix(1.0, 3.0, falloff(300.0, 2500.0, height));
      glow = mix(glow, luminance(glow) * vec3f(0.77, 1.05, 0.96), 0.8 * frame.tempest.w);
    }

    let haze = airTowards(uv, dir, 0.5 * (t0 + t1));
    let stride = (t1 - t0) / f32(steps);
    var shadow = 1.0;
    for (var s = 0; s < steps; s++) {
      let t = t0 + (f32(s) + 0.5) * stride;
      let p = origin + along * t;
      let edge = max(1.0 - dot(p, p) / sq(shaft.radius), 0.0);
      let drop = (frame.altitude + dir.y * t) / shaft.centre.y;
      // Thinning out at the top keeps the relief of the cloud's base from showing in the rain.
      let density = shaft.density * streaks * edge * mix(0.45, 1.0, drop) * falloff(0.75, 1.0, drop);
      let through = exp(-density * RAIN_EXTINCTION * stride);
      if (s == 0 || frame.tempest.w == 0.0) {
        let lit = opticalDepthAt(dir * t);
        let tau = lit.w * textureSampleLevel(lightField, linearRepeat, lit.xyz, 0.0).r;
        shadow = mix(shadowing(tau), exp(-tau), frame.tempest.w);
      }
      let light = (sun * shadow + glow + flash) * haze.a + haze.rgb;
      if (t > clouds) {
        behind = vec4f(behind.rgb + behind.a * (1.0 - through) * light, behind.a * through);
      } else {
        front = vec4f(front.rgb + front.a * (1.0 - through) * light, front.a * through);
      }
    }
  }
  return Layers(front, behind);
}

/// Radiance of a lightning channel (rgb) and its distance (a).
fn bolt(dir: vec3f) -> vec4f {
  let bound = phenomena.boltBound;
  if (phenomena.boltCount == 0u || frame.flash.w <= 0.0) { return vec4f(0.0); }
  if (length(bound.xyz - dir * max(dot(bound.xyz, dir), 0.0)) > bound.w) { return vec4f(0.0); }
  var core = 0.0;
  var nearest = 0.0;
  for (var i = 0u; i < phenomena.boltCount; i++) {
    let s = phenomena.bolt[i];
    let near = dot(s.start, dir);
    let far = dot(s.end, dir);
    let a = s.start - dir * near;
    let b = s.end - dir * far - a;
    let h = clamp(-dot(a, b) / max(dot(b, b), 1e-3), 0.0, 1.0);
    let t = mix(near, far, h);
    if (t <= 0.0) { continue; }
    let pixel = t * frame.pixelAngle;
    let width = max(1.5, pixel * 0.5);
    let d = length(a + b * h);
    let light = s.brightness * (exp(-sq(d / width)) + 0.006 / (1.0 + sq(d / 20.0)));
    if (light > core) {
      core = light;
      nearest = t;
    }
  }
  return vec4f(LIGHTNING_COLOR * core * frame.flash.w * mix(40.0, 7.0, frame.night), nearest);
}

/// Coloured rings around a bright centre, as droplets diffract light backwards (glory) and forwards
/// (corona), around 0. `radius` is that of the first red ring in degrees.
fn rings(angle: f32, radius: f32) -> vec3f {
  let order = angle / (radius * vec3f(1.0, 0.83, 0.69));
  return cos(2.0 * PI * order) * exp(-0.95 * order);
}

/// Shadow of a rounded part of the aircraft between two points, all relative to its centre.
fn shadowOf(q: vec3f, a: vec3f, b: vec3f, radius: f32, blur: f32) -> f32 {
  let ab = (b - a) - frame.light * dot(b - a, frame.light);
  let aq = q - (a - frame.light * dot(a, frame.light));
  let d = length(aq - ab * clamp(dot(aq, ab) / max(dot(ab, ab), 1e-3), 0.0, 1.0));
  // A part narrower than the penumbra hides only some of the sun.
  return falloff(radius - blur, radius + blur, d) * min(1.4 * radius / blur, 1.0);
}

/// Shadow (0 to 1) of the aircraft at `v` relative to it.
fn aircraftShadow(v: vec3f) -> f32 {
  let behind = -dot(v, frame.light);
  if (behind < 5.0) { return 0.0; }
  let q = v + frame.light * behind;
  // Half the penumbra, and some for the depth of the cloud's surface.
  let blur = 0.5 + 0.0025 * behind;
  let r = phenomena.right;
  let f = phenomena.forward;
  let jet = phenomena.jet == 1u;
  let nose = select(3.2, 7.5, jet);
  let wing = select(vec3f(0.3, 5.0, 1.0), vec3f(1.0, 4.6, 1.5), jet);
  let sweep = f * select(0.0, 4.5, jet);
  var dark = shadowOf(q, f * nose, -f * nose, 0.9, blur);
  dark = max(dark, shadowOf(q, f * wing.x, r * wing.y - sweep, wing.z, blur));
  dark = max(dark, shadowOf(q, f * wing.x, -r * wing.y - sweep, wing.z, blur));
  return max(dark, shadowOf(q, r * 2.2 - f * nose, -r * 2.2 - f * nose, 0.45, blur));
}

/// What droplets and the aircraft do to the light of a cloud at `distance`: a factor to its colour.
fn cloudOptics(dir: vec3f, distance: f32, transmittance: f32) -> vec3f {
  let v = dir * distance - phenomena.offset;
  let mu = dot(normalize(v), frame.light);
  if (abs(mu + 0.13) < 0.58) { return vec3f(1.0); }
  let angle = antisolarAngle(normalize(v));
  let near = exp(-distance / 12000.0) * smoothstep(30.0, 200.0, distance);
  if (angle < 14.0) {
    let lit = opticalDepthAt(phenomena.offset);
    let sun = exp(-lit.w * textureSampleLevel(lightField, linearRepeat, lit.xyz, 0.0).r);
    // The shadow takes up the middle.
    let glory = 1.0 + 0.6 * sun * near * rings(angle, 3.4) * smoothstep(0.3, 1.6, angle);
    return glory * (1.0 - 0.7 * sun * near * aircraftShadow(v) * falloff(6.0, 14.0, angle));
  }
  if (angle < 44.0) {
    let band = (angle - vec3f(39.6, 38.9, 38.0)) / 2.2;
    let bow = exp(-band * band);
    return 1.0 + 0.09 * near * bow;
  }
  if (angle > 170.0) {
    return 1.0 + 0.9 * rings(180.0 - angle, 3.4) * transmittance * near;
  }
  return vec3f(1.0);
}

/// The 22° halo with sundogs, as ice crystals would add to their phase function.
fn iceHalo(dir: vec3f) -> vec3f {
  let angle = degrees(acos(clamp(dot(dir, frame.light), -1.0, 1.0)));
  if (angle < 20.5 || angle > 40.0) { return vec3f(0.0); }
  // Sharp and red inside, fading to white outwards.
  let out = angle - vec3f(21.6, 21.85, 22.05);
  let beyond = max(out, vec3f(0.0));
  let ring = smoothstep(vec3f(-0.6), vec3f(0.4), out) * (exp(-beyond / 0.9) + 0.18 * exp(-beyond / 6.0));
  // Plate crystals lie flat and gather the light level with the sun.
  let level = degrees(asin(clamp(dir.y, -1.0, 1.0)) - asin(frame.light.y));
  let dogs = 5.0 * exp(-sq(level / 0.9)) * falloff(0.5, 0.8, frame.light.y);
  return ring * (0.4 + dogs) * falloff(28.0, 40.0, angle);
}
