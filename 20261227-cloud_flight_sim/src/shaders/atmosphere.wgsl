// Physically based atmosphere, after Hillaire 2020, "A Scalable and Production Ready Sky and
// Atmosphere Rendering Technique". Lengths in this file are in kilometres unless noted.
//
// The 2D tables are volumes one slice deep: every texture type a pipeline uses adds considerably to
// its compile time, and these are read next to the cloud volumes.

@group(0) @binding(10) var transmittanceLut: texture_3d<f32>;
@group(0) @binding(11) var multiScatterLut: texture_3d<f32>;
@group(0) @binding(12) var skyViewLut: texture_3d<f32>;
@group(0) @binding(13) var aerialLut: texture_3d<f32>;

// Texels of the tables, as in atmosphere.ts.
const TRANSMITTANCE_SIZE = vec2f(256.0, 64.0);
const SKY_VIEW_SIZE = vec2f(192.0, 128.0);

const ATMO_BOTTOM = 6360.0;
const ATMO_TOP = 6460.0;
const RAYLEIGH = vec3f(5.802e-3, 13.558e-3, 33.1e-3);
const MIE_SCATTER = 3.996e-3;
const MIE_EXTINCTION = 4.44e-3;
const MIE_HEIGHT = 1.2;
// Share of moonlight that the air scatters. All of it would look like a blue day.
const MOONLIT_AIR = vec3f(0.42, 0.36, 0.3);
const SUN_ANGULAR_RADIUS = 0.00465;

// Aerial perspective froxels: slice depth grows cubically up to this range (metres).
const AERIAL_RANGE = 220000.0;

struct Medium {
  rayleigh: vec3f,
  mie: f32,
  extinction: vec3f,
}

fn mediumAt(height: f32) -> Medium {
  let rayleigh = RAYLEIGH * exp(-height / 8.0);
  let mieDensity = exp(-height / MIE_HEIGHT);
  let ozone = frame.ozone * max(0.0, 1.0 - abs(height - 25.0) / 15.0);
  return Medium(rayleigh, MIE_SCATTER * mieDensity, rayleigh + MIE_EXTINCTION * mieDensity + ozone);
}

fn rayleighPhase(mu: f32) -> f32 { return 3.0 / (16.0 * PI) * (1.0 + mu * mu); }

fn henyeyGreenstein(mu: f32, g: f32) -> f32 {
  let d = 1.0 + g * g - 2.0 * g * mu;
  return (1.0 - g * g) / (4.0 * PI * d * sqrt(d));
}

fn miePhase(mu: f32) -> f32 {
  return mix(henyeyGreenstein(mu, 0.76), henyeyGreenstein(mu, 0.93), 0.12);
}

// As in clouds.wgsl, the functions ending in "At" return where to sample a table.

fn transmittanceAt(r: f32, mu: f32) -> vec3f {
  let h = sqrt(ATMO_TOP * ATMO_TOP - ATMO_BOTTOM * ATMO_BOTTOM);
  let rho = sqrt(max(r * r - ATMO_BOTTOM * ATMO_BOTTOM, 0.0));
  let d = max(-r * mu + sqrt(max(r * r * (mu * mu - 1.0) + ATMO_TOP * ATMO_TOP, 0.0)), 0.0);
  let dMin = ATMO_TOP - r;
  let dMax = rho + h;
  let uv = vec2f((d - dMin) / (dMax - dMin), rho / h);
  return vec3f((uv * (TRANSMITTANCE_SIZE - 1.0) + 0.5) / TRANSMITTANCE_SIZE, 0.5);
}

/// How much of the sun or moon is above the horizon at height `r` when its zenith cosine is `mu`.
fn discVisibility(r: f32, mu: f32) -> f32 {
  let horizon = -sqrt(max(1.0 - sq(ATMO_BOTTOM / r), 0.0));
  return smoothstep(-SUN_ANGULAR_RADIUS, SUN_ANGULAR_RADIUS, mu - horizon);
}

/// Share of the light from a disc at zenith cosine `mu` that reaches height `r` (from the planet centre).
fn transmittanceTo(r: f32, mu: f32) -> vec3f {
  return discVisibility(r, mu) *
    textureSampleLevel(transmittanceLut, linearClamp, transmittanceAt(r, mu), 0.0).rgb;
}

/// Illuminance from `frame.light` at an altitude in metres, before any cloud shadowing.
fn directLight(altitude: f32) -> vec3f {
  return frame.illuminance * transmittanceTo(ATMO_BOTTOM + max(altitude, 1.0) * 1e-3, frame.light.y);
}

fn multiScatterAt(r: f32, mu: f32) -> vec3f {
  let uv = vec2f(mu * 0.5 + 0.5, (r - ATMO_BOTTOM) / (ATMO_TOP - ATMO_BOTTOM));
  return vec3f((uv * 31.0 + 0.5) / 32.0, 0.5);
}

/// Light scattered towards the viewer per unit length and unit illuminance, given the transmittance to
/// the sun or moon and the multiply scattered light.
fn atmosphereSource(m: Medium, cosView: f32, through: vec3f, ambient: vec3f) -> vec3f {
  let direct = through * (m.rayleigh * rayleighPhase(cosView) + m.mie * miePhase(cosView));
  return direct + ambient * (m.rayleigh + m.mie);
}

/// Distance to the planet or the top of the atmosphere; .y is 1 when the planet is hit.
fn atmosphereExit(r: f32, mu: f32) -> vec2f {
  let ground = r * r * (mu * mu - 1.0) + ATMO_BOTTOM * ATMO_BOTTOM;
  if (mu < 0.0 && ground >= 0.0) { return vec2f(max(-r * mu - sqrt(ground), 0.0), 1.0); }
  return vec2f(-r * mu + sqrt(max(r * r * (mu * mu - 1.0) + ATMO_TOP * ATMO_TOP, 0.0)), 0.0);
}

// Sky-view parameterisation: azimuth relative to the sun or moon, and elevation relative to the visible
// horizon with resolution concentrated around it. The first slice is the sun's, the second the moon's.
fn horizonAngle(r: f32) -> f32 { return -acos(clamp(ATMO_BOTTOM / r, 0.0, 1.0)); }

fn skyViewAt(dir: vec3f, source: vec3f, slice: f32) -> vec3f {
  let r = ATMO_BOTTOM + max(frame.altitude, 1.0) * 1e-3;
  let e = asin(clamp(dir.y, -1.0, 1.0)) - horizonAngle(r);
  let v = 0.5 + 0.5 * sign(e) * sqrt(abs(e) / (PI * 0.5 + 0.05));
  let sourceXz = normalize(source.xz + vec2f(1e-6, 0.0));
  let viewXz = normalize(dir.xz + vec2f(1e-6, 0.0));
  let azimuth = acos(clamp(dot(sourceXz, viewXz), -1.0, 1.0));
  return vec3f((vec2f(sqrt(azimuth / PI), v) * (SKY_VIEW_SIZE - 1.0) + 0.5) / SKY_VIEW_SIZE, 0.25 + 0.5 * slice);
}

// What is left of the night without a moon: starlight, and the faint glow of the air itself.
const STARLIGHT = 1e-4 * vec3f(2.8, 4.4, 7.2);

fn skyRadiance(dir: vec3f) -> vec3f {
  var sky = textureSampleLevel(skyViewLut, linearClamp, skyViewAt(dir, frame.sun, 0.0), 0.0).rgb;
  if (frame.night > 0.0) {
    sky += textureSampleLevel(skyViewLut, linearClamp, skyViewAt(dir, frame.moon, 1.0), 0.0).rgb;
  }
  return sky;
}

/// In-scattered light (rgb) and transmittance (a) between the camera and `distance` metres away.
fn aerialPerspective(uv: vec2f, distance: f32) -> vec4f {
  let slices = f32(textureDimensions(aerialLut).z);
  let w = pow(clamp(distance / AERIAL_RANGE, 0.0, 1.0), 1.0 / 3.0) * slices;
  let s = textureSampleLevel(aerialLut, linearClamp, vec3f(uv, (w - 0.5) / slices), 0.0);
  // Fade to nothing within the first slice.
  let fade = min(w, 1.0);
  return vec4f(s.rgb * fade, mix(1.0, s.a, fade));
}

/// The same towards the great storm in direction `dir`, or without one. The air is as clear as on the
/// best of days, or it would not show from afar, and much of it lies in the shade of the anvil.
fn airTowards(uv: vec2f, dir: vec3f, distance: f32) -> vec4f {
  if (frame.tempest.w == 0.0) { return aerialPerspective(uv, distance); }
  let haze = aerialPerspective(uv, mix(distance, 24000.0 * (1.0 - exp(-distance / 45000.0)), frame.tempest.w));
  let shaded = 1.0 - 0.7 * tempestGloom(dir * distance * 0.75);
  return vec4f(mix(haze.rgb, vec3f(luminance(haze.rgb)), 0.4 * frame.tempest.w) * shaded, haze.a);
}
