// Noise in space, for patterns on a sphere without seams.

fn latticeHash(p: vec3i) -> vec3u {
  var v = vec3u(p) * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> vec3u(16u);
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return v;
}

fn cellRandom(p: vec3i) -> vec3f { return vec3f(latticeHash(p) >> vec3u(8u)) / 16777216.0; }

/// Gradient noise from about -1 to 1.
fn gradientNoise(p: vec3f) -> f32 {
  let cell = vec3i(floor(p));
  let f = p - floor(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  var sum = 0.0;
  for (var i = 0; i < 8; i++) {
    let o = vec3i(i & 1, (i >> 1u) & 1, (i >> 2u) & 1);
    let g = cellRandom(cell + o) * 2.0 - 1.0;
    let w = mix(1.0 - u, u, vec3f(o));
    sum += w.x * w.y * w.z * dot(g, f - vec3f(o));
  }
  return sum * 1.6;
}

/// Sum of octaves from a wavelength down to about two footprints, in the unit of `p`.
fn fractal(p: vec3f, wavelength: f32, footprint: f32, octaves: i32) -> f32 {
  var sum = 0.0;
  var amplitude = 0.5;
  var length_ = wavelength;
  for (var i = 0; i < octaves; i++) {
    let share = smoothstep(1.5, 3.0, length_ / footprint);
    if (share == 0.0) { break; }
    sum += share * amplitude * gradientNoise(p / length_ + f32(i) * 17.3);
    amplitude *= 0.52;
    length_ *= 0.47;
  }
  return sum;
}

fn fractalVector(p: vec3f, wavelength: f32, footprint: f32, octaves: i32) -> vec3f {
  return vec3f(fractal(p, wavelength, footprint, octaves), fractal(p + 771.0, wavelength, footprint, octaves),
    fractal(p - 393.0, wavelength, footprint, octaves));
}
