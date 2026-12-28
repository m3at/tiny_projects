@group(0) @binding(16) var<storage, read_write> ambientOut: Ambient;

@compute @workgroup_size(8, 8)
fn transmittanceMain(@builtin(global_invocation_id) id: vec3u) {
  let uv = vec2f(id.xy) / (TRANSMITTANCE_SIZE - 1.0);
  let h = sqrt(ATMO_TOP * ATMO_TOP - ATMO_BOTTOM * ATMO_BOTTOM);
  let rho = h * uv.y;
  let r = sqrt(rho * rho + ATMO_BOTTOM * ATMO_BOTTOM);
  let dMin = ATMO_TOP - r;
  let d = dMin + uv.x * (rho + h - dMin);
  let mu = select((h * h - rho * rho - d * d) / (2.0 * r * d), 1.0, d == 0.0);
  let steps = 64;
  let dt = d / f32(steps);
  var tau = vec3f(0.0);
  for (var i = 0; i < steps; i++) {
    let t = (f32(i) + 0.5) * dt;
    let height = sqrt(r * r + t * t + 2.0 * r * mu * t) - ATMO_BOTTOM;
    tau += mediumAt(height).extinction * dt;
  }
  textureStore(volumeOut, id, vec4f(exp(-tau), 1.0));
}

@compute @workgroup_size(8, 8)
fn multiScatterMain(@builtin(global_invocation_id) id: vec3u) {
  let uv = vec2f(id.xy) / 31.0;
  let mu = uv.x * 2.0 - 1.0;
  let r = ATMO_BOTTOM + max(uv.y, 0.0005) * (ATMO_TOP - ATMO_BOTTOM);
  let sun = vec3f(sqrt(max(1.0 - mu * mu, 0.0)), mu, 0.0);
  var second = vec3f(0.0);
  var transfer = vec3f(0.0);
  let directions = 64;
  for (var i = 0; i < directions; i++) {
    let y = 1.0 - (f32(i) + 0.5) * 2.0 / f32(directions);
    let phi = f32(i) * 2.39996323;
    let dir = vec3f(sqrt(1.0 - y * y) * cos(phi), y, sqrt(1.0 - y * y) * sin(phi));
    let hit = atmosphereExit(r, y);
    let dt = hit.x / 20.0;
    var through = vec3f(1.0);
    for (var s = 0; s < 20; s++) {
      let t = (f32(s) + 0.5) * dt;
      let p = vec3f(0.0, r, 0.0) + dir * t;
      let pr = length(p);
      let m = mediumAt(pr - ATMO_BOTTOM);
      let scatter = m.rayleigh + m.mie;
      let stepT = exp(-m.extinction * dt);
      let integral = (1.0 - stepT) / m.extinction * through;
      let cosSun = dot(p, sun) / pr;
      let direct = transmittanceTo(pr, cosSun);
      second += direct * scatter * integral / (4.0 * PI);
      transfer += scatter * integral;
      through *= stepT;
    }
    if (hit.y > 0.0) {
      let p = normalize(vec3f(0.0, r, 0.0) + dir * hit.x);
      let cosSun = dot(p, sun);
      let direct = transmittanceTo(ATMO_BOTTOM, cosSun);
      second += through * direct * max(cosSun, 0.0) * 0.1 / PI;
    }
  }
  second /= f32(directions);
  transfer /= f32(directions);
  textureStore(volumeOut, id, vec4f(second / (1.0 - transfer), 1.0));
}

/// Sunlight that the air has scattered more than once. The table is too coarse for how steeply it falls
/// in twilight, unless it is interpolated as an exponential.
fn twilightGlow(r: f32, mu: f32) -> vec3f {
  let plain = textureSampleLevel(multiScatterLut, linearClamp, multiScatterAt(r, mu), 0.0).rgb;
  let depth = -frame.sun.y;
  if (depth < 0.02) { return plain; }
  let step = 2.0 / 31.0;
  let cell = floor((mu + 1.0) / step);
  let low = textureSampleLevel(multiScatterLut, linearClamp, multiScatterAt(r, cell * step - 1.0), 0.0).rgb;
  let high = textureSampleLevel(multiScatterLut, linearClamp, multiScatterAt(r, (cell + 1.0) * step - 1.0), 0.0).rgb;
  let steep = exp(mix(log(low + 1e-9), log(high + 1e-9), (mu + 1.0) / step - cell));
  return mix(plain, steep, smoothstep(0.02, 0.05, depth));
}

@compute @workgroup_size(8, 8)
fn skyViewMain(@builtin(global_invocation_id) id: vec3u) {
  let uv = vec2f(id.xy) / (SKY_VIEW_SIZE - 1.0);
  let r = ATMO_BOTTOM + max(frame.altitude, 1.0) * 1e-3;
  let v = uv.y * 2.0 - 1.0;
  let elevation = clamp(horizonAngle(r) + sign(v) * v * v * (PI * 0.5 + 0.05), -PI * 0.5, PI * 0.5);
  let azimuth = uv.x * uv.x * PI;
  let slice = select(id.z, frame.index % 2u, frame.night > 0.0 && frame.reset < 1.0);
  let lunar = slice == 1u;
  let height = select(frame.sun.y, frame.moon.y, lunar);
  let illuminance = select(frame.sunlight, frame.moonlight * MOONLIT_AIR, lunar);
  let sun = vec3f(sqrt(max(1.0 - height * height, 0.0)), height, 0.0);
  let dir = vec3f(cos(elevation) * cos(azimuth), sin(elevation), cos(elevation) * sin(azimuth));
  let hit = atmosphereExit(r, dir.y);
  let cosView = dot(dir, sun);
  let steps = 40;
  var through = vec3f(1.0);
  var light = vec3f(0.0);
  var previous = 0.0;
  for (var i = 0; i < steps; i++) {
    let next = hit.x * sq(f32(i + 1) / f32(steps));
    let dt = next - previous;
    let p = vec3f(0.0, r, 0.0) + dir * (previous + dt * 0.4);
    previous = next;
    let pr = length(p);
    let m = mediumAt(pr - ATMO_BOTTOM);
    let stepT = exp(-m.extinction * dt);
    let cosSun = dot(p, sun) / pr;
    let direct = transmittanceTo(pr, cosSun);
    var bounced = vec3f(0.0);
    if (lunar) {
      bounced = textureSampleLevel(multiScatterLut, linearClamp, multiScatterAt(pr, cosSun), 0.0).rgb;
    } else {
      bounced = twilightGlow(pr, cosSun);
    }
    let source = atmosphereSource(m, cosView, direct, bounced);
    light += source * (1.0 - stepT) / m.extinction * through;
    through *= stepT;
  }
  light *= illuminance;
  if (lunar) {
    // The glow comes from a layer high up, so that there is more of it towards the horizon.
    let layer = 1.0 / sqrt(1.0 - sq(cos(elevation) * 0.985));
    light += frame.night * through * mix(STARLIGHT, vec3f(0.8e-4, 1.6e-4, 0.7e-4), 0.35) * layer * step(hit.y, 0.5);
  }
  textureStore(volumeOut, vec3u(id.xy, slice), vec4f(light, 1.0));
}

/// Integrates haze front to back through the view frustum, shadowed by the clouds.
@compute @workgroup_size(8, 8)
fn aerialMain(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(volumeOut);
  let uv = (vec2f(id.xy) + 0.5) / vec2f(size.xy);
  let dir = viewRay(uv);
  let r = ATMO_BOTTOM + max(frame.altitude, 1.0) * 1e-3;
  let cosView = dot(dir, frame.light);
  // By moonlight there may still be a glow from below the horizon.
  let moonlit = frame.night > 0.0;
  let illuminance = select(frame.illuminance, frame.illuminance * MOONLIT_AIR, moonlit);
  let jitter = dither(vec2f(id.xy), frame.index);
  var through = vec3f(1.0);
  var light = vec3f(0.0);
  var previous = 0.0;
  for (var i = 0u; i < size.z; i++) {
    let next = AERIAL_RANGE * pow(f32(i + 1u) / f32(size.z), 3.0);
    let mid = mix(previous, next, 0.5);
    let shadowAt = dir * mix(previous, next, jitter);
    let dt = (next - previous) * 1e-3;
    previous = next;
    let p = vec3f(0.0, r, 0.0) + dir * mid * 1e-3;
    let pr = max(length(p), ATMO_BOTTOM);
    let m = mediumAt(pr - ATMO_BOTTOM);
    let shade = opticalDepthAt(shadowAt);
    let tau = shade.w * textureSampleLevel(lightField, linearRepeat, shade.xyz, 0.0).r;
    let stepT = exp(-m.extinction * dt);
    let cosLight = dot(p, frame.light) / pr;
    let direct = shadowing(tau) * transmittanceTo(pr, cosLight);
    let glow = twilightGlow(pr, dot(p, frame.sun) / pr);
    var bounced = glow;
    if (moonlit) {
      bounced = textureSampleLevel(multiScatterLut, linearClamp, multiScatterAt(pr, cosLight), 0.0).rgb;
    }
    bounced *= 1.0 - 0.9 * tempestGloom(shadowAt);
    var source = illuminance * atmosphereSource(m, cosView, direct, bounced);
    if (moonlit) { source += (frame.sunlight * glow + frame.night * STARLIGHT) * (m.rayleigh + m.mie); }
    light += source * (1.0 - stepT) / m.extinction * through;
    through *= stepT;
    textureStore(volumeOut, vec3u(id.xy, i), vec4f(light, dot(through, vec3f(1.0 / 3.0))));
  }
}

/// Averages the sky into the few ambient colours that clouds, water and terrain need.
@compute @workgroup_size(8, 8)
fn ambientMain(@builtin(global_invocation_id) id: vec3u) {
  if (any(id != vec3u(0))) { return; }
  var up = vec3f(0.0);
  let count = 128;
  for (var i = 0; i < count; i++) {
    let y = (f32(i) + 0.5) / f32(count);
    let phi = f32(i) * 2.39996323;
    let dir = vec3f(sqrt(1.0 - y * y) * cos(phi), y, sqrt(1.0 - y * y) * sin(phi));
    up += skyRadiance(dir);
  }
  ambientOut.sky = up / f32(count);
  // A fireball is bright enough to light the clouds, and so is an aurora.
  ambientOut.sky += vec3f(0.6, 1.0, 0.9) * 0.0011 * max(frame.meteor.w - 1.0, 0.0);
  ambientOut.sky += frame.rare.y * vec3f(0.8, 3.2, 1.8) * 1e-4;
  // Light that comes through so much cloud is grey.
  let gloom = tempestGloom(vec3f(0.0));
  let hidden = belowTempest(gloom);
  ambientOut.sky = mix(ambientOut.sky, vec3f(luminance(ambientOut.sky)), 0.7 * gloom) * hidden;
  let r = ATMO_BOTTOM + 0.5;
  let direct = transmittanceTo(r, frame.light.y);
  let lit = hidden * frame.illuminance * direct * max(frame.light.y, 0.0);
  // Sea seen from above: a dark diffuse floor under a layer of haze.
  ambientOut.ground = lit * vec3f(0.035, 0.05, 0.065) / PI + ambientOut.sky * vec3f(0.18, 0.24, 0.3);
}
