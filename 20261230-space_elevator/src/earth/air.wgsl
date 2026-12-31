// What air does to light, for every shader. Lengths are in kilometres unless a name says otherwise.
//
// Scattering follows Hillaire 2020, "A Scalable and Production Ready Sky and Atmosphere Rendering Technique", but is
// integrated for each pixel, from anywhere between the sea and far out in space.

struct Air { light: vec3f, through: vec3f }

/// Optical depth up to space.
var airDepthLut: texture_2d<f32>;
/// Logarithms of what the air scatters more than once, and of the light from the sky on level ground, both per unit
/// of sunlight.
var airGlowLut: texture_2d<f32>;
var skyLightLut: texture_2d<f32>;

const EARTH_KM = EARTH_RADIUS * 1e-3;
/// Height of the air.
const AIR_KM = 90.0;
/// The longest way through it that ends on the ground: sqrt((R + H)² - R²).
const AIR_REACH = 1075.3;
const AIR_DEPTH_SIZE = vec2f(256.0, 96.0);
const AIR_GLOW_SIZE = vec2f(96.0, 32.0);
const SKY_LIGHT_SIZE = vec2f(96.0, 16.0);

// At 640, 545 and 445 nm, about where the display has its primaries.
const RAYLEIGH = vec3f(7.4e-3, 14.0e-3, 31.6e-3);
const OZONE = vec3f(2.0e-3, 1.75e-3, 0.1e-3);
const HAZE = 3.2e-3;
/// What the eye makes of moonlight: dim, silver and blue. In full and true colour, it would look like a day.
const MOON_TINT = vec3f(0.17, 0.225, 0.32);
/// Less of it seems to be scattered by the air.
const MOONLIT_AIR = vec3f(0.12, 0.13, 0.14);

struct Medium {
  rayleigh: vec3f,
  haze: f32,
  extinction: vec3f,
}

fn mediumAt(height: f32) -> Medium {
  let h = max(height, 0.0);
  let rayleigh = RAYLEIGH * exp(-h / 8.0 - sq(max(h - 60.0, 0.0) / 20.0));
  // Most of it lies low. A trace of dust and droplets stays up in the stratosphere, and shows after sunset.
  let haze = HAZE * (exp(-h / 1.3) + 0.012 * exp(-sq((h - 19.0) / 6.0)));
  let ozone = OZONE * max(1.0 - abs(h - 25.0) / 15.0, 0.0);
  return Medium(rayleigh, haze, rayleigh + 1.11 * haze + ozone);
}

fn rayleighPhase(mu: f32) -> f32 { return 3.0 / (16.0 * PI) * (1.0 + mu * mu); }

fn henyeyGreenstein(mu: f32, g: f32) -> f32 {
  let d = 1.0 + g * g - 2.0 * g * mu;
  return (1.0 - g * g) / (4.0 * PI * d * sqrt(d));
}

fn hazePhase(mu: f32) -> f32 {
  return mix(henyeyGreenstein(mu, 0.74), henyeyGreenstein(mu, 0.95), 0.1);
}

/// Where the table has the way from a height towards the cosine `mu` of the zenith angle.
fn airDepthAt(height: f32, mu: f32) -> vec2f {
  let h = clamp(height, 0.0, AIR_KM);
  let r = EARTH_KM + h;
  let rho = sqrt(h * (2.0 * EARTH_KM + h));
  let top = (AIR_KM - h) * (2.0 * EARTH_KM + AIR_KM + h);
  let d = max(-r * mu + sqrt(max(r * r * mu * mu + top, 0.0)), 0.0);
  let least = AIR_KM - h;
  let uv = saturate(vec2f((d - least) / (rho + AIR_REACH - least), rho / AIR_REACH));
  return (uv * (AIR_DEPTH_SIZE - 1.0) + 0.5) / AIR_DEPTH_SIZE;
}

fn airDepth(height: f32, mu: f32) -> vec3f {
  return textureSampleLevel(airDepthLut, linearClamp, airDepthAt(height, mu), 0.0).rgb;
}

/// Cosine of the zenith angle at which the horizon is.
fn horizonCosine(height: f32) -> f32 {
  let h = max(height, 0.0);
  return -sqrt(h * (2.0 * EARTH_KM + h)) / (EARTH_KM + h);
}

/// Share of the light from the disc of the sun or moon that reaches a height within the air.
fn lightThrough(height: f32, mu: f32) -> vec3f {
  let visible = smoothstep(-SUN_RADIUS, SUN_RADIUS, mu - horizonCosine(height));
  if (visible == 0.0) { return vec3f(0.0); }
  return visible * exp(-airDepth(height, mu));
}

/// The same from any height, up to where the penumbra of the Earth is far wider than the air.
fn lightReaching(height: f32, mu: f32) -> vec3f {
  if (height < AIR_KM) { return lightThrough(height, mu); }
  if (mu > 0.0) { return vec3f(1.0); }
  // How high above the ground the light passes that comes from five slices of the disc.
  let r = EARTH_KM + height;
  let sine = sqrt(max(1.0 - mu * mu, 0.0));
  var sum = vec3f(0.0);
  var weights = array(0.1423, 0.2313, 0.2528, 0.2313, 0.1423);
  for (var i = 0; i < 5; i++) {
    let x = f32(i - 2) * 0.4;
    let weight = weights[i];
    let tilt = x * SUN_RADIUS;
    let passing = r * (sine - mu * tilt) - EARTH_KM;
    let slice = 0.2 * SUN_RADIUS * r * -mu;
    if (passing > AIR_KM) { sum += weight; continue; }
    // Air above the ground bends light around the Earth, and lets a red rest of it through.
    let open = smoothstep(-slice - 4.0, max(slice, 4.0), passing);
    sum += weight * open * grazing(passing);
  }
  return sum;
}

fn skyTable(table: texture_2d<f32>, size: vec2f, height: f32, mu: f32) -> vec3f {
  // Finer around the horizon, where twilight falls off steeply.
  let x = 0.5 + 0.5 * sign(mu) * sqrt(abs(mu));
  let uv = vec2f(x, sqrt(saturate(height / AIR_KM)));
  return exp(textureSampleLevel(table, linearClamp, (uv * (size - 1.0) + 0.5) / size, 0.0).rgb);
}

/// Light that the air scatters after the first time, per unit of illuminance and of what scatters.
fn airGlow(height: f32, mu: f32) -> vec3f { return skyTable(airGlowLut, AIR_GLOW_SIZE, height, mu); }

/// Irradiance from the sky on level ground, per unit of the illuminance above the air.
fn skyLight(height: f32, mu: f32) -> vec3f { return skyTable(skyLightLut, SKY_LIGHT_SIZE, height, mu); }

/// A ray from the camera, as seen from the point where it is closest to the ground.
struct Path {
  // Distances at which it enters the air, is lowest, and leaves the air or meets the ground.
  start: f32,
  low: f32,
  end: f32,
  // Height of a straight line at its lowest, below zero if it meets the ground.
  bottom: f32,
  hits: bool,
}

fn pathAlong(dir: vec3f) -> Path {
  let r = EARTH_KM + frame.altitude * 1e-3;
  let along = dot(dir, frame.zenith);
  let bottom = length(dir - frame.zenith * along) * r - EARTH_KM;
  let shell = intersectShell(dir, AIR_KM * 1e3) * 1e-3;
  let ground = intersectShell(dir, 0.0) * 1e-3;
  let hits = ground.x > 0.0;
  let start = max(shell.x, 0.0);
  let end = max(select(shell.y, ground.x, hits), start);
  return Path(start, clamp(-r * along, start, end), end, bottom, hits);
}

/// Height of the ray at a distance.
fn heightAlong(path: Path, dir: vec3f, distance: f32) -> f32 {
  let s = distance + (EARTH_KM + frame.altitude * 1e-3) * dot(dir, frame.zenith);
  let r = EARTH_KM + path.bottom;
  return path.bottom + s * s / (r + sqrt(r * r + s * s));
}

/// Cosine of the angle between the zenith and a direction, at a distance along the ray.
fn cosineAlong(dir: vec3f, distance: f32, height: f32, towards: vec3f) -> f32 {
  let r = EARTH_KM + frame.altitude * 1e-3;
  return (dot(frame.zenith, towards) * r + dot(dir, towards) * distance) / (EARTH_KM + height);
}

/// Transmittance along a ray that passes the ground at a height.
fn grazing(low: f32) -> vec3f {
  let h = clamp(low, 0.0, AIR_KM);
  return exp(-airDepth(AIR_KM, -sqrt((AIR_KM - h) * (2.0 * EARTH_KM + AIR_KM + h)) / (EARTH_KM + AIR_KM)));
}

/// Light scattered towards the camera per kilometre.
fn airSource(m: Medium, height: f32, dir: vec3f, distance: f32, shade: f32) -> vec3f {
  let sunCosine = cosineAlong(dir, distance, height, frame.sun);
  let toSun = dot(dir, frame.sun);
  let phase = m.rayleigh * rayleighPhase(toSun) + m.haze * hazePhase(toSun);
  let scattering = m.rayleigh + m.haze;
  var light = frame.sunlight * (shade * lightThrough(height, sunCosine) * phase + airGlow(height, sunCosine) * scattering);
  if (sunCosine < 0.0) {
    let moonCosine = cosineAlong(dir, distance, height, frame.moon);
    let toMoon = dot(dir, frame.moon);
    let moonPhase = m.rayleigh * rayleighPhase(toMoon) + m.haze * hazePhase(toMoon);
    light += frame.moonlight * MOONLIT_AIR * (lightThrough(height, moonCosine) * moonPhase + airGlow(height, moonCosine) * scattering);
  }
  return light;
}

/// Light of the sun and moon at a point, through air and past the limb of the Earth.
fn sunlightAt(p: vec3f) -> vec3f {
  let q = (p - frame.origin) * 1e-3;
  let c = q + vec3f(0.0, EARTH_KM, 0.0);
  let r = length(c);
  // Without the loss of subtracting two large radii.
  let height = (dot(q, q) + 2.0 * EARTH_KM * q.y) / (r + EARTH_KM);
  var shade = 1.0;
  if (height < 14.0) { shade = cumulusShade(cumulusLightAt(vec3f(q.x, max(height * 1000.0 - CUMULUS_FLOOR, 60.0), -q.z), 0.0).r); }
  return shade * (frame.sunlight * lightReaching(height, dot(c, frame.sun) / r) +
    frame.moonlight * lightReaching(height, dot(c, frame.moon) / r));
}

/// What the air between the camera and a point adds and lets through.
fn airBefore(p: vec3f) -> Air {
  let distance = length(p) * 1e-3;
  let dir = p / max(length(p), 1e-3);
  if (distance < 0.05 || (frame.altitude > AIR_KM * 1e3 && dot(dir, frame.zenith) >= 0.0)) {
    return Air(vec3f(0.0), vec3f(1.0));
  }
  let path = pathAlong(dir);
  let start = path.start;
  let end = min(path.end, distance);
  if (end <= start) { return Air(vec3f(0.0), vec3f(1.0)); }
  let fromLow = clamp(path.low, start, end);
  // Steps get longer away from where the air is densest.
  let ahead = fromLow - start < 0.5 * (end - start);
  var light = vec3f(0.0);
  var through = vec3f(1.0);
  var before = start;
  let steps = 6;
  for (var i = 1; i <= steps; i++) {
    let x = f32(i) / f32(steps);
    let next = start + (end - start) * select(1.0 - sq(1.0 - x), sq(x), ahead);
    let middle = 0.5 * (before + next);
    let height = heightAlong(path, dir, middle);
    let m = mediumAt(height);
    let passed = exp(-m.extinction * (next - before));
    light += through * airSource(m, height, dir, middle, 1.0) * (1.0 - passed) / m.extinction;
    through *= passed;
    before = next;
  }
  if (distance > 0.1) { return withClouds(Air(light, through), p, dir, distance); }
  return Air(light, through);
}

/// Lays the clouds between the camera and a point, which are but fog from so near, before the air.
fn withClouds(air: Air, p: vec3f, dir: vec3f, distance: f32) -> Air {
  // Only where there are any: up to 14 km, and near the tether, which is where things are.
  let eye = -frame.origin;
  let climb = dir.y * 1000.0;
  var near = 0.0;
  var far = min(distance, 50.0);
  if (abs(climb) > 1.0) {
    let a = (500.0 - eye.y) / climb;
    let b = (13500.0 - eye.y) / climb;
    near = max(near, min(a, b));
    far = min(far, max(a, b));
  }
  if (far <= near || (abs(climb) <= 1.0 && (eye.y < 500.0 || eye.y > 13500.0))) { return air; }
  var depth = 0.0;
  var middle = 0.0;
  let steps = 10;
  let stride = (far - near) / f32(steps);
  for (var i = 0; i < steps; i++) {
    let t = near + (f32(i) + 0.5) * stride;
    let at = eye + dir * t * 1000.0;
    let c = vec3f(at.x, at.y - CUMULUS_FLOOR, -at.z);
    let own = textureSampleLevel(cumulusField, linearClamp, cumulusAt(c, cumulusLevel(c, 0.0)), 0.0).g * stride;
    depth += own;
    middle += own * t;
  }
  if (depth < 1e-4) { return air; }
  let at = dir * middle / depth * 1000.0;
  let through = exp(-depth * 1000.0 * CUMULUS_EXTINCTION);
  let height = max((eye.y + at.y) * 1e-3, 0.0);
  let fog = sunlightAt(at) * 0.14 + frame.sunlight * skyLight(height, dot(frame.zenith, frame.sun)) * 0.2;
  return Air(air.light * through + fog * (1.0 - through), air.through * through);
}
