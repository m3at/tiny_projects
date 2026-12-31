// Gradient noise for the sky and the moon.

/// Smooth noise around 0 that has no grid to it: gradients at the corners of a lattice.
fn starGradient(cell: vec3f, f: vec3f) -> f32 {
  let h = hash31(cell) * 6.2831853;
  let z = hash31(cell + 71.7) * 2.0 - 1.0;
  let r = sqrt(1.0 - z * z);
  return dot(vec3f(r * cos(h), r * sin(h), z), f);
}

fn starNoise(p: vec3f) -> f32 {
  let i = floor(p);
  let f = p - i;
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  var corners = array<f32, 8>();
  for (var c = 0; c < 8; c++) {
    let o = vec3f(f32(c & 1), f32((c >> 1) & 1), f32(c >> 2));
    corners[c] = starGradient(i + o, f - o);
  }
  let x = mix(vec4f(corners[0], corners[2], corners[4], corners[6]), vec4f(corners[1], corners[3], corners[5], corners[7]), u.x);
  let y = mix(x.xz, x.yw, u.y);
  return mix(y.x, y.y, u.z);
}

fn starFbm(p: vec3f, octaves: i32) -> f32 {
  var sum = 0.0;
  var scale = 0.5;
  var q = p;
  for (var i = 0; i < octaves; i++) {
    sum += scale * starNoise(q);
    q = vec3f(0.8 * q.x + 0.6 * q.z, q.y, 0.8 * q.z - 0.6 * q.x) * 2.07 + vec3f(3.1, 7.7, 1.3);
    scale *= 0.55;
  }
  return sum + 0.5;
}

