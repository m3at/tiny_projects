// How much light a point inside a cloud scatters towards the viewer.
//
// Single scattering of sunlight is evaluated exactly. Everything after the first bounce comes
// from a small network trained on a path tracer (tools/train). `network` is generated from the
// weights.

struct Scattering {
  // Multiply scattered sunlight, per unit of illuminance.
  sun: f32,
  // Share of the ambient light that comes from the sky rather than from below.
  sky: f32,
}

/// Draine's phase function, the bulk of Mie scattering for ~10 µm droplets.
/// Jendersie & d'Eon 2023, "An Approximate Mie Scattering Function for Fog and Cloud Rendering".
fn draine(mu: f32, g: f32, a: f32) -> f32 {
  let d = 1.0 + g * g - 2.0 * g * mu;
  return (1.0 - g * g) * (1.0 + a * mu * mu) /
    (4.0 * PI * (1.0 + a * (1.0 + 2.0 * g * g) / 3.0) * d * sqrt(d));
}

/// Droplet phase function. The extreme forward peak is folded into EXTINCTION, and a softer
/// lobe stands in for it to keep the silver lining.
fn cloudPhase(mu: f32) -> f32 {
  return mix(draine(mu, 0.556, 22.0), henyeyGreenstein(mu, 0.9), 0.2);
}

fn scatteringFeatures(
  c: vec3f, level: u32, dir: vec3f, cloud: CloudSample, tauSun: vec2f, light: vec3f,
) -> array<f32, 24> {
  // Spelled out, as Firefox rejects a type alias where the plain array is expected.
  var x: array<f32, 24>;
  x[0] = cloud.density;
  // Mean density around the point and towards the sun, at radii that double from VOXEL. Written out
  // because Firefox guards every computed array index. Radii below that of the level are all the same.
  x[1] = cloud.mean;
  x[2] = x[1];
  if (level < 1u) { x[2] = meanDensity(c, 1u); }
  x[3] = x[2];
  if (level < 2u) { x[3] = meanDensity(c, 2u); }
  x[4] = x[3];
  if (level < 3u) { x[4] = meanDensity(c, 3u); }
  x[5] = x[4];
  if (level < 4u) { x[5] = meanDensity(c, 4u); }
  x[6] = meanDensity(c + frame.light * 48.0, level);
  x[7] = meanDensity(c + frame.light * 96.0, max(1u, level));
  x[8] = meanDensity(c + frame.light * 192.0, max(2u, level));
  x[9] = meanDensity(c + frame.light * 384.0, max(3u, level));
  x[10] = meanDensity(c + frame.light * 768.0, max(4u, level));
  // Droplets scatter mostly forward, so what lies further along the view ray matters.
  x[11] = meanDensity(c + dir * 90.0, max(1u, level));
  x[12] = meanDensity(c + dir * 360.0, max(3u, level));
  let mu = dot(dir, frame.light);
  x[13] = mu;
  x[14] = exp(4.0 * (mu - 1.0));
  x[15] = log(1.0 + tauSun.x);
  x[16] = log(1.0 + light.g);
  x[17] = log(1.0 + light.b);
  x[18] = dir.y;
  x[19] = frame.light.y;
  // Fine structure the averages above cannot see: creases are darker than bulges.
  x[20] = log(1.0 + cloud.depth * 0.1);
  x[21] = cloud.relief.x;
  x[22] = cloud.relief.y;
  x[23] = log(1.0 + tauSun.y);
  return x;
}

/// Wrenninge-style octaves: each bounce is dimmer, sees less extinction and is more isotropic.
/// A cheap stand-in for the network, for clouds that are mirrored in the water.
fn octaveScattering(mu: f32, tauSun: f32, light: vec3f) -> Scattering {
  var sun = 0.0;
  var energy = 0.55;
  var extinction = 0.4;
  var g = 0.5;
  for (var i = 0; i < 3; i++) {
    sun += energy * henyeyGreenstein(mu, g) * exp(-tauSun * extinction);
    energy *= 0.6;
    extinction *= 0.35;
    g *= 0.5;
  }
  let up = 1.0 / (1.0 + 0.35 * light.g);
  let down = 1.0 / (1.0 + 0.35 * light.b);
  return Scattering(sun, up / (up + down));
}

fn multipleScattering(
  c: vec3f, level: u32, dir: vec3f, cloud: CloudSample, tauSun: vec2f, light: vec3f,
) -> Scattering {
  let y = network(scatteringFeatures(c, level, dir, cloud, tauSun, light));
  return Scattering(y.x, clamp(y.y, 0.0, 1.0));
}

/// Optical depth towards the sun: a few detailed taps nearby, then the light volume. Returns the
/// total, and the share of the detailed taps alone.
fn sunOpticalDepth(c: vec3f, level: u32, footprint: f32, noise: f32) -> vec2f {
  let scale = max(1.0, 0.5 * f32(1u << level));
  var tau = 0.0;
  var start = 0.0;
  for (var i = 0; i < 4; i++) {
    let end = scale * array(14.0, 42.0, 95.0, 190.0)[i];
    let t = mix(start, end, 0.25 + 0.5 * noise);
    tau += sampleCloud(c + frame.light * t, level, footprint + (end - start) * 0.3).density * (end - start);
    start = end;
  }
  tau *= EXTINCTION;
  return vec2f(tau + sampleLight(c + frame.light * start, level).r, tau);
}
