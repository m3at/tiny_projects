// The tables of air.wgsl, which only depend on the air and are computed once.

var tableOut: texture_storage_2d<rgba16float, write>;

fn storeTable(id: vec3u, value: vec3f) { textureStore(tableOut, id.xy, vec4f(value, 1.0)); }

@compute @workgroup_size(8, 8)
fn airDepthTable(@builtin(global_invocation_id) id: vec3u) {
  let uv = vec2f(id.xy) / (AIR_DEPTH_SIZE - 1.0);
  let rho = AIR_REACH * uv.y;
  let h = sqrt(rho * rho + EARTH_KM * EARTH_KM) - EARTH_KM;
  let r = EARTH_KM + h;
  let least = AIR_KM - h;
  let d = least + uv.x * (rho + AIR_REACH - least);
  let mu = select(clamp((AIR_REACH * AIR_REACH - rho * rho - d * d) / (2.0 * r * d), -1.0, 1.0), 1.0, d < 1e-3);
  // The two halves around the lowest point.
  let low = clamp(-r * mu, 0.0, d);
  var depth = vec3f(0.0);
  let steps = 96;
  for (var side = 0; side < 2; side++) {
    let far = select(d - low, -low, side == 1);
    for (var i = 0; i < steps; i++) {
      let a = far * sq(f32(i) / f32(steps));
      let b = far * sq(f32(i + 1) / f32(steps));
      let t = low + 0.5 * (a + b);
      let height = h + (t * t + 2.0 * r * mu * t) / (sqrt(max(r * r + t * t + 2.0 * r * mu * t, 0.0)) + r);
      depth += mediumAt(height).extinction * abs(b - a);
    }
  }
  storeTable(id, depth);
}

fn tableCosine(x: f32) -> f32 {
  let s = x * 2.0 - 1.0;
  return s * abs(s);
}

/// Light of the sun that a ray collects within the air, scattered once and more often, and what the ray meets.
struct Gathered { light: vec3f, through: vec3f, end: vec3f, hits: bool }

fn gather(h: f32, dir: vec3f, sun: vec3f) -> Gathered {
  let r = EARTH_KM + h;
  let b = r * dir.y;
  let ground = b * b - h * (2.0 * EARTH_KM + h);
  let hits = dir.y < 0.0 && ground >= 0.0;
  let top = b * b + (AIR_KM - h) * (2.0 * EARTH_KM + AIR_KM + h);
  let end = max(select(-b + sqrt(max(top, 0.0)), -b - sqrt(max(ground, 0.0)), hits), 0.0);
  let steps = 32;
  var light = vec3f(0.0);
  var through = vec3f(1.0);
  let mu = dot(dir, sun);
  for (var i = 0; i < steps; i++) {
    let a = end * sq(f32(i) / f32(steps));
    let dt = end * sq(f32(i + 1) / f32(steps)) - a;
    let p = vec3f(0.0, r, 0.0) + dir * (a + 0.5 * dt);
    let pr = length(p);
    let height = pr - EARTH_KM;
    let m = mediumAt(height);
    let passed = exp(-m.extinction * dt);
    let sunCosine = dot(p, sun) / pr;
    let source = lightThrough(height, sunCosine) * (m.rayleigh * rayleighPhase(mu) + m.haze * hazePhase(mu)) +
      airGlow(height, sunCosine) * (m.rayleigh + m.haze);
    light += through * source * (1.0 - passed) / m.extinction;
    through *= passed;
  }
  return Gathered(light, through, normalize(vec3f(0.0, r, 0.0) + dir * end), hits);
}

fn spiral(i: i32, count: i32) -> vec3f {
  let y = 1.0 - (f32(i) + 0.5) * 2.0 / f32(count);
  let phi = f32(i) * 2.39996323;
  let s = sqrt(1.0 - y * y);
  return vec3f(s * cos(phi), y, s * sin(phi));
}

/// Computed several times, each time from the result before: with every round, light may be scattered once more often.
/// The usual shortcut, one round that takes the light all around for the same as here, fails in the shadow of the
/// Earth, where it turns the sky away from the dawn olive instead of rose.
@compute @workgroup_size(8, 8)
fn airGlowTable(@builtin(global_invocation_id) id: vec3u) {
  let uv = vec2f(id.xy) / (AIR_GLOW_SIZE - 1.0);
  let mu = tableCosine(uv.x);
  let h = max(sq(uv.y) * AIR_KM, 0.01);
  let sun = vec3f(sqrt(max(1.0 - mu * mu, 0.0)), mu, 0.0);
  var sum = vec3f(0.0);
  let count = 96;
  for (var i = 0; i < count; i++) {
    let ray = gather(h, spiral(i, count), sun);
    sum += ray.light;
    if (ray.hits) {
      let cosine = dot(ray.end, sun);
      sum += ray.through * lightThrough(0.0, cosine) * max(cosine, 0.0) * 0.12 / PI;
    }
  }
  storeTable(id, log(sum / f32(count) + 1e-12));
}

@compute @workgroup_size(8, 8)
fn skyLightTable(@builtin(global_invocation_id) id: vec3u) {
  let uv = vec2f(id.xy) / (SKY_LIGHT_SIZE - 1.0);
  let mu = tableCosine(uv.x);
  let h = max(sq(uv.y) * AIR_KM, 0.01);
  let sun = vec3f(sqrt(max(1.0 - mu * mu, 0.0)), mu, 0.0);
  var sum = vec3f(0.0);
  let count = 256;
  for (var i = 0; i < count / 2; i++) {
    let dir = spiral(i, count);
    sum += gather(h, dir, sun).light * dir.y;
  }
  storeTable(id, log(sum * 4.0 * PI / f32(count) + 1e-12));
}
