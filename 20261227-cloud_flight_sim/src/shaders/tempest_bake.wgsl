// Bakes the shape of the great storm, a slice of height at a time, and the light within it.

@group(0) @binding(83) var<uniform> tempestSlice: vec4u;

/// Cross-section of the storm as (radius, height) in km, from the eye up its wall, over the top, out
/// along the anvil and back under it.
const PROFILE = array(
  vec2f(5.6, 0.85), vec2f(6.4, 2.4), vec2f(8.6, 4.8), vec2f(11.8, 8.0), vec2f(14.8, 10.8), vec2f(17.2, 12.9),
  vec2f(19.2, 13.7), vec2f(22.0, 13.8), vec2f(26.0, 13.3), vec2f(32.0, 12.6), vec2f(45.0, 11.7), vec2f(45.0, 11.5),
  vec2f(35.0, 10.8), vec2f(29.0, 9.5), vec2f(25.6, 8.4), vec2f(24.2, 7.4), vec2f(25.2, 5.4),
  vec2f(24.4, 4.2), vec2f(21.8, 3.3), vec2f(20.6, 2.4), vec2f(18.2, 1.8));
const PROFILE_POINTS = 21;

fn profileDistance(p: vec2f) -> f32 {
  var nearest = 1e9;
  var side = 1.0;
  var b = PROFILE[PROFILE_POINTS - 1] * 1000.0;
  for (var i = 0; i < PROFILE_POINTS; i++) {
    let a = PROFILE[i] * 1000.0;
    let e = b - a;
    let w = p - a;
    let q = w - e * clamp(dot(w, e) / dot(e, e), 0.0, 1.0);
    nearest = min(nearest, dot(q, q));
    let crossing = vec3<bool>(p.y >= a.y, (p.y < b.y), (e.x * w.y > e.y * w.x));
    if (all(crossing) || !any(crossing)) { side = -side; }
    b = a;
  }
  return side * sqrt(nearest);
}

/// Noise without what is finer than the cells of the volume, some 600 m.
fn shapeAt(p: vec3f, period: f32) -> vec4f {
  return textureSampleLevel(shapeTile, linearRepeat, p / period, log2(max(600.0 * 128.0 / period, 1.0)));
}

fn blendMin(a: f32, b: f32, k: f32) -> f32 {
  let h = max(k - abs(a - b), 0.0) / k;
  return min(a, b) - h * h * k * 0.25;
}

fn blendMax(a: f32, b: f32, k: f32) -> f32 { return -blendMin(-a, -b, k); }

/// Low bands of cloud that spiral into the storm: distance to their surface, and how dense they are.
fn feederBands(p: vec3f, angle: f32, radius: f32) -> vec2f {
  const ARMS = 6.0;
  let turns = (angle - 1.9 * log(radius / 22000.0)) / (2.0 * PI) * ARMS;
  let arm = floor(turns + 0.5);
  // The arms are 0.47 times as far apart as along a circle.
  let across = (turns - arm) * 2.0 * PI * radius / ARMS * 0.47;
  let clumps = shapeAt(vec3f(p.x, 3000.0, p.z), 30000.0);
  let vigour = smoothstep(0.32, 0.62, clumps.g) * smoothstep(18000.0, 23000.0, radius) * falloff(30000.0, 46000.0, radius);
  // Turrets of all heights, and gaps between them.
  let turret = shapeAt(vec3f(p.x, 5000.0, p.z), 9500.0).r;
  let half = 400.0 + 900.0 * vigour * turret * (0.4 + clumps.r);
  let width = 1200.0 + 1200.0 * vigour * (0.4 + turret);
  // Ends sink away instead of being cut off, and then thin out, for sheets thinner than its cells would
  // turn into ribs in the volume.
  let thick = min(width, half);
  let sunk = 2000.0 * sq(1.0 - vigour) + 900.0 * falloff(0.12, 0.42, turret);
  let d = (length(vec2f(across / width, (p.y - 950.0 - half) / half)) - 1.0) * thick;
  return vec2f(d + min(sunk, 0.25 * thick) + max(sunk - 0.8 * thick, 0.0), falloff(0.25, 0.8, sunk / thick));
}

/// Updraughts that shoot up through the anvil around the eye, one of them far beyond all others.
fn towers(p: vec3f) -> f32 {
  const HEADS = array(vec4f(24500.0, 12200.0, 0.0, 8300.0), vec4f(28500.0, 11000.0, 8000.0, 5600.0), vec4f(20500.0, 11500.0, -9000.0, 5200.0));
  var d = 1e9;
  for (var i = 0; i < 3; i++) { d = blendMin(d, distance(p, HEADS[i].xyz) - HEADS[i].w, 1500.0); }
  // Heads upon heads, nowhere round.
  d -= (shapeAt(p, 21000.0).r - 0.45) * 5200.0 + (shapeAt(p.zxy, 9000.0).r - 0.45) * 2600.0;
  for (var i = 0; i < 11; i++) {
    let h = hash22(vec2i(i, 3), 71);
    let angle = (f32(i) + 0.7 * h.x) * 2.0 * PI / 11.0;
    let radius = mix(20500.0, 27500.0, h.y);
    let size = mix(2300.0, 4300.0, h.z);
    // The others stand the lower the further they are from it.
    let top = mix(13700.0, 15600.0, h.w) + 1900.0 * cos(angle) - 0.2 * (radius - 20500.0);
    var q = p - vec3f(cos(angle) * radius, 0.0, sin(angle) * radius);
    q.y = max(q.y - top + size, min(q.y - 11000.0, 0.0));
    d = blendMin(d, length(q) - size, 1500.0);
  }
  return d;
}

@compute @workgroup_size(8, 8)
fn bakeTempest(@builtin(global_invocation_id) id: vec3u) {
  let texel = id + tempestSlice.xyz;
  let uvw = (vec3f(texel) + 0.5) / TEMPEST_FIELD_SIZE;
  let angle = uvw.x * 2.0 * PI;
  let radius = tempestRadius(uvw.y);
  let height = uvw.z * TEMPEST_TOP;
  let p = vec3f(cos(angle) * radius, height, sin(angle) * radius);

  // Drawn out along the spiral, as everything here is.
  let swirl = angle - 1.1 * log(radius / 20000.0);
  let s = vec3f(cos(swirl) * radius, height, sin(swirl) * radius);
  let broad = shapeAt(s, 60000.0);
  let lobes = shapeAt(s + vec3f(0.0, 7000.0, 0.0), 26000.0);
  // The edge of the anvil streams out in plumes along the spiral.
  let plumes = shapeAt(vec3f(cos(swirl), 0.0, sin(swirl)) * 24000.0, 26000.0);
  let anvil = smoothstep(23000.0, 32000.0, radius) * smoothstep(7800.0, 10500.0, height);
  // The body is a little out of round.
  // The wind aloft drives the anvil away from the highest tops.
  var r = radius + 9000.0 * cos(angle) * anvil - (broad.g - 0.5) * mix(5200.0, 13000.0, anvil) * smoothstep(7000.0, 16000.0, radius)
    - (lobes.a - 0.5) * mix(1500.0, 5000.0, anvil) - (plumes.g + 0.6 * plumes.a - 0.8) * 10000.0 * anvil;
  // Tops overshoot in domes above the wall of the eye.
  let crown = smoothstep(10000.0, 13500.0, height) * falloff(20000.0, 30000.0, radius);
  let h = height - crown * (lobes.r - 0.45) * 2400.0 - anvil * (broad.a - 0.5) * 900.0;
  var d = profileDistance(vec2f(r, h));

  let outside = smoothstep(12500.0, 17500.0, radius);
  var laminar = outside * falloff(7600.0, 10500.0, height) * smoothstep(3000.0, 4800.0, height);
  // The stadium: terraces around the eye.
  laminar = max(laminar, 0.55 * (1.0 - outside) * smoothstep(1500.0, 5000.0, height) * falloff(12500.0, 15500.0, height));
  var amplitude = mix(950.0, 330.0, laminar);
  amplitude = mix(amplitude, 420.0 * falloff(34000.0, 52000.0, radius) + 60.0, anvil);

  let tops = towers(p);
  amplitude = mix(amplitude, 1000.0, smoothstep(-500.0, 500.0, d - tops));
  d = blendMin(d, tops, 1200.0);
  // Between the outer wall and that of the eye lies a dark hall, open to the sea.
  let hall = length(vec2f((radius - 13800.0) / 5400.0, max(height - 1000.0, 0.0) / 3400.0));
  let vault = (1.0 - hall) * 3200.0 - (lobes.r - 0.4) * 3000.0;
  d = blendMax(d, vault, 700.0);

  let bands = feederBands(p, angle, radius);
  let feeding = smoothstep(-700.0, 700.0, d - bands.x);
  d = blendMin(d, bands.x, 900.0);
  amplitude = mix(amplitude, 500.0, feeding);
  laminar *= 1.0 - feeding;

  // Ice thins out towards the edge of the anvil.
  let ice = mix(1.0, mix(0.02, 0.5, falloff(28000.0, 50000.0, radius)), anvil);
  // Between its bubbles and downdraughts the inside is far from even.
  let caverns = mix(1.0, smoothstep(0.32, 0.62, lobes.b), smoothstep(300.0, 1200.0, -d));
  // Low down it is torn, so that one sees something rush by in there.
  let torn = mix(0.04, 0.3, smoothstep(0.35, 0.65, shapeAt(s, 5000.0).g));
  let inside = mix(mix(0.15, 1.0, caverns), torn, smoothstep(150.0, 600.0, -d) * falloff(5000.0, 7000.0, height));
  textureStore(volumeOut, texel, vec4f(d, ice * inside * mix(1.0, bands.y, feeding), amplitude, laminar));
}

/// Mean density around a point `p` relative to the centre, for steps of that size.
fn meanTempest(p: vec3f, blur: f32) -> f32 {
  let radius = length(p.xz);
  let field = textureSampleLevel(tempestField, linearRepeat,
    tempestCoord(atan2(p.z, p.x) - frame.tempest.z, radius, p.y, TEMPEST_FIELD_SIZE), 0.0);
  return smoothstep(-0.5 * blur, 0.5 * blur, -field.r - max(TEMPEST_INNER - radius, 0.0)) * field.g;
}

@compute @workgroup_size(8, 8)
fn lightTempest(@builtin(global_invocation_id) id: vec3u) {
  let texel = id + tempestSlice.xyz;
  let uvw = (vec3f(texel) + 0.5) / TEMPEST_LIGHT_SIZE;
  let angle = uvw.x * 2.0 * PI;
  let radius = tempestRadius(uvw.y);
  let p = vec3f(cos(angle) * radius, uvw.z * TEMPEST_TOP, sin(angle) * radius);
  let out = vec3f(p.x, 0.0, p.z) / radius * select(-1.0, 1.0, radius > 13800.0);
  let directions = array(frame.light, vec3f(0.0, 1.0, 0.0), vec3f(0.0, -1.0, 0.0), out);
  var tau = vec4f(0.0);
  for (var axis = 0; axis < 4; axis++) {
    let toLight = directions[axis];
    var t = 0.0;
    var stride = 260.0;
    for (var i = 0; i < 18; i++) {
      var q = p + toLight * (t + stride * 0.5);
      q.y += dot(q.xz - p.xz, q.xz - p.xz) / (2.0 * EARTH_RADIUS);
      if (q.y > TEMPEST_TOP || q.y < 0.0 || dot(q.xz, q.xz) > sq(TEMPEST_REACH)) { break; }
      tau[axis] += meanTempest(q, 500.0 + stride) * stride;
      t += stride;
      stride *= 1.26;
    }
  }
  textureStore(volumeOut, texel, min(tau * TEMPEST_EXTINCTION, vec4f(400.0)));
}
