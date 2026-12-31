// Ocean surface as three cascades of an inverse FFT over a JONSWAP-like directional spectrum.

var<storage, read_write> spectrum: array<vec4f>;
var<storage, read_write> field: array<vec4f>;
var wavesOut: texture_storage_2d_array<rgba16float, write>;
var wavesMip: texture_2d_array<f32>;
// How far apart in `field` the values along a line are, and how far lines are.
var<uniform> strides: vec2u;
var<storage, read_write> waveInfoOut: array<f32, 32>;

const N = 256u;
/// Metres per second, of the trade wind near the anchor.
const WIND = 7.0;
const G = 9.81;
const CUTOFFS = array(0.0, 0.14, 0.9, 60.0);

/// Four random numbers of 24 bits (PCG4D).
fn scramble(seed: vec4u) -> vec4u {
  var v = seed * 1664525u + 1013904223u;
  v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
  v ^= v >> vec4u(16u);
  v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
  return v >> vec4u(8u);
}

fn hashGaussian(id: vec3u) -> vec4f {
  let u = (vec4f(scramble(vec4u(id, id.x ^ (id.y << 12u)))) + 1.0) / 16777217.0;
  let r = sqrt(-2.0 * log(u.xz));
  return vec4f(r.x * cos(2.0 * PI * u.y), r.x * sin(2.0 * PI * u.y),
    r.y * cos(2.0 * PI * u.w), r.y * sin(2.0 * PI * u.w));
}

/// Omnidirectional JONSWAP height spectrum as a density over the 2D wave vector.
fn waveSpectrum(k: f32) -> f32 {
  let omega = sqrt(G * k);
  let fetch = 100000.0;
  let u = WIND;
  let peak = 22.0 * pow(G * G / (u * fetch), 1.0 / 3.0);
  let alpha = 0.076 * pow(u * u / (fetch * G), 0.22);
  let sigma = select(0.09, 0.07, omega <= peak);
  let bump = pow(3.3, exp(-sq(omega - peak) / (2.0 * sq(sigma * peak))));
  let s = alpha * G * G / pow(omega, 5.0) * exp(-1.25 * pow(peak / omega, 4.0)) * bump;
  // d(omega)/dk converts to a wavenumber spectrum; 1/k spreads it over the circle.
  let ripple = exp(-sq(k * 0.006));
  return s * 0.5 * sqrt(G / k) / k * ripple;
}

fn spreading(k: vec2f, length_: f32) -> f32 {
  let c = dot(k / length_, normalize(vec2f(1.0, 0.35)));
  return (0.12 + 0.88 * pow(max(c, 0.0), 4.0)) / 1.79;
}

fn waveVector(id: vec2u, cascade: u32) -> vec2f {
  let n = vec2f(select(vec2i(id), vec2i(id) - i32(N), id >= vec2u(N / 2u)));
  return n * 2.0 * PI / WAVE_LENGTHS[cascade];
}

@compute @workgroup_size(8, 8)
fn initSpectrum(@builtin(global_invocation_id) id: vec3u) {
  let k = waveVector(id.xy, id.z);
  let kl = length(k);
  var h = vec4f(0.0);
  if (kl > max(CUTOFFS[id.z], 1e-4) && kl <= CUTOFFS[id.z + 1u]) {
    let dk = 2.0 * PI / WAVE_LENGTHS[id.z];
    let mirrored = vec3u((vec2u(N) - id.xy) % N, id.z);
    let forward = sqrt(waveSpectrum(kl) * spreading(k, kl) * 0.25) * dk;
    let backward = sqrt(waveSpectrum(kl) * spreading(-k, kl) * 0.25) * dk;
    h = vec4f(hashGaussian(id).xy * forward, hashGaussian(mirrored).xy * vec2f(1.0, -1.0) * backward);
  }
  spectrum[id.x + N * (id.y + N * id.z)] = h;
}

/// Tabulates how much slope variance lies beyond a given wavenumber, for filtering glitter.
@compute @workgroup_size(8, 8)
fn initTail(@builtin(global_invocation_id) id: vec3u) {
  if (any(id != vec3u(0))) { return; }
  var tail = 0.0;
  for (var i = 31; i >= 0; i--) {
    for (var j = 15; j >= 0; j--) {
      let k = exp2((f32(i) + (f32(j) + 0.5) / 16.0 - 20.0) * 0.5);
      let dk = k * 0.6931 * 0.5 / 16.0;
      tail += k * k * waveSpectrum(k) * k * dk;
    }
    // Capillary waves the gravity spectrum leaves out.
    waveInfoOut[i] = tail + 0.001 * WIND;
  }
}

fn turned(v: vec2f) -> vec2f { return vec2f(-v.y, v.x); }

fn complexMul(a: vec2f, b: vec2f) -> vec2f { return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }

@compute @workgroup_size(8, 8)
fn evolve(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x + N * (id.y + N * id.z);
  let k = waveVector(id.xy, id.z);
  let kl = length(k);
  // Negative, so that each component travels along its own wave vector: downwind.
  let phase = -sqrt(G * kl) * frame.time;
  let e = vec2f(cos(phase), sin(phase));
  let h0 = spectrum[i];
  let h = complexMul(h0.xy, e) + complexMul(h0.zw, vec2f(e.x, -e.y));
  // Pack two real signals per complex transform: slopes, then height and horizontal compression.
  let ih = turned(h);
  let slopes = ih * k.x + turned(ih) * k.y;
  let height = h + ih * kl;
  field[i] = vec4f(slopes, height);
}

// Workgroup memory is cleared by generated code that is slow to compile, so the transform works in
// place on a single line.
var<workgroup> line: array<vec4f, N>;

/// Radix-4 Stockham transform of `line`.
fn transform(local: u32) {
  for (var span = 1u; span < N; span *= 4u) {
    let k = local % span;
    let angle = 0.5 * PI * f32(k) / f32(span);
    var v: array<vec4f, 4>;
    for (var i = 0u; i < 4u; i++) {
      let w = vec2f(cos(angle * f32(i)), sin(angle * f32(i)));
      let x = line[local + i * N / 4u];
      v[i] = vec4f(complexMul(x.xy, w), complexMul(x.zw, w));
    }
    workgroupBarrier();
    let a = v[0] + v[2];
    let b = v[0] - v[2];
    let c = v[1] + v[3];
    let d = (v[1] - v[3]).yxwz * vec4f(-1.0, 1.0, -1.0, 1.0);
    let o = (local - k) * 4u + k;
    line[o] = a + c;
    line[o + span] = b + d;
    line[o + span * 2u] = a - c;
    line[o + span * 3u] = b - d;
    workgroupBarrier();
  }
}

/// One workgroup per line: rows first, and then columns, whose results are what the waves look like.
@compute @workgroup_size(8, 8)
fn transformLines(@builtin(global_invocation_id) id: vec3u) {
  let group = id.xy / 8u;
  let local = id.x % 8u + 8u * (id.y % 8u);
  let start = strides.y * group.x + N * N * group.y;
  for (var i = local; i < N; i += 64u) { line[i] = field[start + i * strides.x]; }
  workgroupBarrier();
  transform(local);
  for (var i = local; i < N; i += 64u) {
    if (strides.x == 1u) { field[start + i] = line[i]; } else { textureStore(wavesOut, vec2u(group.x, i), group.y, line[i]); }
  }
}

@compute @workgroup_size(8, 8)
fn waveMip(@builtin(global_invocation_id) id: vec3u) {
  let uv = (vec2f(id.xy) + 0.5) / vec2f(textureDimensions(wavesOut));
  textureStore(wavesOut, id.xy, id.z, textureSampleLevel(wavesMip, linearRepeat, uv, id.z, 0.0));
}
