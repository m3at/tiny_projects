// What the night has behind its clouds: stars, the Milky Way, the moon and shooting stars.

// Three times the size that it has, which is how large people remember it.
const MOON_RADIUS = 0.0135;

/// Turns a direction to galactic axes: to the centre of the Milky Way, along its plane, and to its pole.
fn galactic(dir: vec3f) -> vec3f {
  return vec3f(dot(dir, frame.galaxy), dot(dir, cross(frame.galaxyPole, frame.galaxy)), dot(dir, frame.galaxyPole));
}

fn starHash(cell: vec3f) -> vec4f {
  return vec4f(scramble(vec4u(vec3u(cell + 512.0), 7u))) / 16777216.0;
}

/// At most one star in each cell of a grid on the faces of a cube, where `share` of the cells have one.
/// `least` is the brightness of the faintest, and those near the horizon, at a `height` of 0, twinkle. Points any finer would flicker on their way between pixels.
fn starLayer(g: vec3f, cells: f32, share: f32, least: f32, height: f32) -> vec3f {
  let a = abs(g);
  let axis = select(select(vec3f(0.0, 0.0, 1.0), vec3f(0.0, 1.0, 0.0), a.y > a.z), vec3f(1.0, 0.0, 0.0), a.x > max(a.y, a.z));
  let onCube = g / dot(a, axis);
  // Half a cell keeps rounding from telling neighbours apart on the axis that is always 1.
  let cell = floor(onCube * cells + 0.5 * axis);
  let hash = starHash(cell);
  if (hash.x > share) { return vec3f(0.0); }
  let place = mix(cell + 0.2 + 0.6 * hash.yzw, onCube * cells, axis);
  let off = distance(normalize(place), g) / frame.pixelAngle;
  // As in the real sky, there are three times as many stars of each magnitude as of the one before.
  let flux = least * pow(max(fract(hash.x * 7919.0), 0.01), -0.77);
  let warmth = fract(hash.y * 977.0);
  let tint = mix(vec3f(0.62, 0.8, 1.25), vec3f(1.3, 0.85, 0.5), warmth * warmth);
  let twinkle = 1.0 + 0.45 * sq(sq(1.0 - saturate(height))) *
    sin(frame.time * (5.0 + 6.0 * hash.z) + 40.0 * hash.w);
  // Only the brightest glow.
  return tint * flux * twinkle * (exp(-sq(off / 0.78)) + 0.05 * smoothstep(0.02, 0.1, flux) * exp(-off / 1.8));
}

/// The Milky Way, without the stars that stand out from it.
fn milkyWay(g: vec3f) -> vec3f {
  let core = smoothstep(-0.3, 1.0, g.x);
  let height = g.z;
  let width = mix(0.11, 0.19, core);
  if (abs(height) > width * 2.6) { return vec3f(0.0); }
  // Everything is drawn out along the plane.
  let along = g * vec3f(1.0, 1.0, 2.2);
  let broad = textureSampleLevel(shapeTile, linearRepeat, along * 0.42 + 0.31, 0.0);
  let fine = textureSampleLevel(detailTile, linearRepeat, along * 0.8 + broad.a * 0.12, 0.0);
  let finest = textureSampleLevel(detailTile, linearRepeat, along * 2.7 + fine.a * 0.06, 0.0);
  let grain = textureSampleLevel(detailTile, linearRepeat, g * 8.3, 0.0);
  let band = exp(-sq(height / width)) * (0.25 + 0.8 * core) * (0.45 + 1.1 * broad.g);
  let bulge = 1.5 * exp(-(sq(height / 0.12) + sq((1.0 - g.x) / 0.06)));
  // Dust gathers in the plane, and frays out of it where the band is widest.
  let wander = height - 0.09 * (broad.a - 0.5) - 0.012;
  let lane = exp(-sq(wander / mix(0.03, 0.06, core)));
  let murk = 0.5 * fine.b + 0.3 * finest.b + 0.2 * grain.b + 0.12 * (fine.g - 0.6);
  let dust = smoothstep(0.4, 0.64, murk + 0.3 * lane - 0.16) * exp(-sq(height / width));
  let clumps = (0.62 + 0.76 * finest.a) * (0.75 + 0.5 * grain.a);
  let light = (band * mix(vec3f(0.62, 0.78, 1.15), vec3f(1.15, 0.88, 0.7), core * 0.8) + bulge * vec3f(1.3, 0.92, 0.6)) * clumps;
  let nebula = smoothstep(0.62, 0.78, finest.a) * exp(-sq(height / 0.05)) * vec3f(0.9, 0.18, 0.34) * core;
  return light * mix(vec3f(1.0), vec3f(0.2, 0.15, 0.12), dust) + nebula * (1.0 - 0.7 * dust);
}

/// Radiance of the moon, with its seas where they are.
fn moonDisc(dir: vec3f, off: f32) -> vec3f {
  let up = normalize(vec3f(0.0, sin(0.4), -cos(0.4)) - frame.moon * dot(vec3f(0.0, sin(0.4), -cos(0.4)), frame.moon));
  let right = cross(frame.moon, up);
  let q = vec2f(dot(dir, right), dot(dir, up)) / MOON_RADIUS;
  let depth = sqrt(max(1.0 - dot(q, q), 0.0));
  let lit = smoothstep(-0.02, 0.3, dot(q.x * right + q.y * up - depth * frame.moon, frame.sun));
  // Position, radius and darkness.
  let seas = array(
    vec4f(-0.28, 0.5, 0.3, 0.9), vec4f(0.24, 0.42, 0.19, 1.0), vec4f(0.42, 0.13, 0.23, 1.0),
    vec4f(0.8, 0.27, 0.1, 1.0), vec4f(0.68, -0.08, 0.16, 0.8), vec4f(0.46, -0.24, 0.1, 0.8),
    vec4f(-0.62, 0.1, 0.32, 0.9), vec4f(-0.3, -0.28, 0.22, 0.8), vec4f(-0.6, -0.38, 0.1, 0.9),
    vec4f(0.0, 0.78, 0.09, 0.5), vec4f(0.05, 0.06, 0.1, 0.5));
  let rough = textureSampleLevel(detailTile, linearRepeat, vec3f(q * 0.35, 0.4), 0.0);
  let bent = q + (rough.ba - 0.5) * 0.3;
  var dark = 0.0;
  for (var i = 0; i < 11; i++) {
    let sea = seas[i];
    dark = max(dark, sea.w * falloff(sea.z * 0.75, sea.z * 1.25, distance(bent, sea.xy)));
  }
  let toTycho = q - vec2f(-0.13, -0.7);
  let rays = exp(-3.5 * length(toTycho)) * (0.5 + 0.5 * cos(9.0 * atan2(toTycho.y, toTycho.x) + 1.0)) + exp(-sq(length(q - vec2f(-0.33, 0.16)) / 0.07));
  let albedo = mix(0.95, 0.42, dark) + 0.25 * rays + 0.3 * (rough.r - 0.6);
  return vec3f(1.0, 0.97, 0.9) * albedo * lit * falloff(0.96, 1.04, off);
}

/// Brightness of the Milky Way, most of which moonlight drowns.
fn bandLevel() -> f32 { return 0.0034 * frame.night * mix(0.35, 1.0, falloff(-0.06, 0.12, frame.moon.y)); }

/// The Milky Way as the sea mirrors it, without any detail.
fn mirroredBand(dir: vec3f) -> vec3f {
  let g = galactic(dir);
  let core = smoothstep(-0.3, 1.0, g.x);
  let across = sq(g.z / mix(0.13, 0.21, core));
  return bandLevel() * exp(-across) * (0.15 + 0.7 * core) * mix(vec3f(0.6, 0.72, 1.0), vec3f(1.0, 0.8, 0.66), core) * smoothstep(0.0, 0.25, dir.y);
}

fn airAbove(dir: vec3f) -> vec3f { return transmittanceTo(ATMO_BOTTOM + frame.altitude * 1e-3, dir.y); }

/// `steady` is the direction without jitter, which would only make points flicker.
fn nightSky(dir: vec3f, steady: vec3f) -> vec3f {
  let off = distance(dir, frame.moon) / MOON_RADIUS;
  // Pale by day, and never so bright at night that its face would burn out.
  let moon = 3.6 / (frame.exposure + 6.0);
  if (off < 1.04) { return moon * moonDisc(dir, off) * airAbove(dir); }
  // Longer exposures without the moon would blow up the stars. Near the top of the air they show by day.
  let visible = falloff(-0.15, -0.035, frame.sun.y) * mix(0.55, 1.0, smoothstep(-0.06, 0.12, frame.moon.y))
    + smoothstep(20000.0, 34000.0, frame.altitude) * smoothstep(-0.05, 0.05, frame.sun.y) * 8.0;
  if (visible <= 0.0) { return vec3f(0.0); }
  var sky = frame.night * moon * vec3f(0.9, 0.96, 1.0) * (0.05 * exp(-(off - 1.0) / 2.2) + 0.018 * exp(-(off - 1.0) / 9.0));
  let g = galactic(steady);
  let band = milkyWay(g);
  // Faint stars crowd where the band is bright.
  let crowd = luminance(band);
  sky += visible * (starLayer(g, 13.0, 0.5, 0.006, dir.y) + starLayer(g, 36.0, 0.3, 0.0022, dir.y) + starLayer(g, 110.0, 0.12 + 0.6 * crowd, 0.001, dir.y));
  sky += band * bandLevel();
  if (frame.meteor.w > 0.0) {
    let path = frame.meteorTail - frame.meteor.xyz;
    let along = saturate(dot(steady - frame.meteor.xyz, path) / max(dot(path, path), 1e-8));
    let miss = distance(steady, frame.meteor.xyz + path * along) / frame.pixelAngle;
    let trace = sq(1.0 - along) * exp(-sq(miss / (0.7 + 0.9 * frame.meteor.w * (1.0 - along))));
    let head = 0.06 * exp(-distance(steady, frame.meteor.xyz) / (0.004 + 0.008 * frame.meteor.w));
    sky += frame.meteor.w * mix(vec3f(0.65, 1.0, 0.9), vec3f(1.2, 0.75, 0.45), along) * (trace + head) * 0.5;
  }
  let air = airAbove(dir);
  // Points of light do not redden as visibly as the sun does.
  return sky * mix(vec3f(luminance(air)), air, 0.35);
}
