// Waves near the camera, from the cascades of waves.wgsl. Lengths in metres.

var waves: texture_2d_array<f32>;
var wavesSampler: sampler;
/// Where the camera is on each cascade.
var<uniform> waveOrigin: array<vec4f, 3>;
/// Variance of the slopes of all waves shorter than a length, by half octaves of the wave number.
var<storage, read> waveTail: array<f32, 32>;

/// No crest is higher.
const HIGHEST_WAVE = 1.7;

struct Waves {
  slope: vec2f,
  height: f32,
  // How much the surface is squeezed at crests, where it breaks.
  fold: f32,
}

/// `across` and `along` span the footprint of the pixel. x is east, z south.
fn wavesAt(xz: vec2f, across: vec2f, along: vec2f) -> Waves {
  var sum = vec4f(0.0);
  var lengths = WAVE_LENGTHS;
  for (var i = 0; i < 3; i++) {
    let scale = 1.0 / lengths[i];
    sum += textureSampleGrad(waves, wavesSampler, waveOrigin[i].xy + xz * scale, i, across * scale, along * scale);
  }
  return Waves(sum.xy, sum.z, sum.w);
}

/// Slope and height of the longer waves.
fn swellAt(xz: vec2f, footprint: f32) -> vec3f {
  var sum = vec3f(0.0);
  var lengths = WAVE_LENGTHS;
  for (var i = 0; i < 2; i++) {
    let scale = 1.0 / lengths[i];
    let mip = log2(max(footprint * scale * 256.0, 1.0));
    sum += textureSampleLevel(waves, wavesSampler, waveOrigin[i].xy + xz * scale, i, mip).xyz;
  }
  return sum;
}

/// Share of the variance of all slopes that waves too short for a footprint have.
fn hiddenWaves(footprint: f32) -> f32 {
  let i = clamp(log2(PI / max(footprint, 0.01)) * 2.0 + 20.0, 0.0, 30.99);
  let j = u32(i);
  return mix(waveTail[j], waveTail[j + 1u], fract(i)) / waveTail[0];
}

/// Distance to the waves along a ray that meets a calm sea at `calm` or, if that is negative, never.
fn meetWaves(dir: vec3f, calm: f32) -> f32 {
  if (frame.altitude > 60.0 || frame.panorama > 0.5) { return calm; }
  // The vertical is not that of the anchor, which may be far.
  let sink = -dot(dir, frame.zenith);
  let start = max((frame.altitude - HIGHEST_WAVE) / max(sink, 1e-4), 0.0);
  if (start > 700.0 || (sink < 0.0 && frame.altitude > HIGHEST_WAVE)) { return calm; }
  let end = min((-sign(sink) * HIGHEST_WAVE - frame.altitude) / -sink, 900.0);
  var t = start;
  var before = vec2f(start, 1.0);
  for (var i = 0; i < 28; i++) {
    let p = dir * t;
    let gap = frame.altitude - sink * t - swellAt(p.xz, t * frame.pixelAngle).z * falloff(300.0, 900.0, t);
    if (gap < 0.02) { return max(mix(before.x, t, before.y / max(before.y - gap, 1e-3)), 0.1); }
    before = vec2f(t, gap);
    t += max(gap / max(0.5 + sink, 0.1), 0.02 * t);
    if (t > end) { return calm; }
  }
  return select(calm, t, sink > 0.0);
}
