// The surface of the sea as three cascades of waves (ocean_waves.wgsl), for all that meets it.

var waves: texture_2d_array<f32>;
var wavesSampler: sampler;
var<uniform> waveOrigin: array<vec4f, 3>;

// Of light that falls straight onto it, water mirrors this much.
const WATER_F0 = 0.02;

struct WaveSample {
  slope: vec2f,
  height: f32,
  fold: f32,
  // The same of the waves that are long enough to break.
  breaking: f32,
}

/// Gives waves the sharp crests and wide troughs that a sum of sines lacks: Stokes' second order, for a wave
/// whose height times its wavenumber is `wave.w`.
fn sharpen(wave: vec4f) -> vec4f {
  return vec4f(wave.xy * max(1.0 + 1.6 * wave.w, 0.3), wave.z * (1.0 + 0.8 * wave.w), wave.w);
}

fn sampleWaves(xz: vec2f, across: vec2f, along: vec2f) -> WaveSample {
  var sum = vec4f(0.0);
  var breaking = 0.0;
  for (var i = 0u; i < 3u; i++) {
    let scale = 1.0 / WAVE_LENGTHS[i];
    let uv = waveOrigin[i].xy + xz * scale;
    sum += sharpen(textureSampleGrad(waves, wavesSampler, uv, i, across * scale, along * scale));
    if (i == 1u) { breaking = sum.w; }
  }
  return WaveSample(sum.xy, sum.z, sum.w, breaking);
}

/// Slope (xy) and height (z) of the sea without the waves that are shorter than about two `footprint`s, of the
/// first `cascades`.
fn swell(xz: vec2f, footprint: f32, cascades: u32) -> vec3f {
  var sum = vec3f(0.0);
  for (var i = 0u; i < cascades; i++) {
    let scale = 1.0 / WAVE_LENGTHS[i];
    let mip = log2(max(footprint * scale * 256.0, 1.0));
    sum += sharpen(textureSampleLevel(waves, wavesSampler, waveOrigin[i].xy + xz * scale, i, mip)).xyz;
  }
  return sum;
}

/// Share of the swell that is left in water of a depth: islands shelter their lagoons and harbours.
fn shelter(depth: f32) -> f32 { return mix(0.12, 1.0, smoothstep(0.0, 14.0, depth)); }

// Waves shorter than this many metres pass under a hull without moving it.
const HULL_WAVES = 6.0;

/// Height of the waves that carry a hull, at a camera-relative point.
fn seaLevel(p: vec3f) -> f32 {
  return swell(p.xz, HULL_WAVES, 3u).z * shelter(-landHeight(p));
}
