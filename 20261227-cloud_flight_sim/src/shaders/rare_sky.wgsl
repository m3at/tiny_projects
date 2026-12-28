// Two sights that most nights do without: noctilucent clouds, and an aurora. Lengths are in kilometres.

/// Ice at the edge of space, which the sun still reaches when it has long set down here.
fn noctilucent(dir: vec3f) -> vec3f {
  let height = 83.0;
  let t = intersectShell(dir, height * 1000.0).y / 1000.0;
  let at = vec3f(0.0, ATMO_BOTTOM + frame.altitude * 1e-3, 0.0) + dir * t;
  let sunlit = transmittanceTo(ATMO_BOTTOM + height, dot(normalize(at), frame.sun));
  if (sunlit.b < 0.001) { return vec3f(0.0); }
  let p = dir.xz * t + vec2f(0.03, 0.05) * frame.time;
  let bend = planar(p / 1500.0, 0.15).ga - 0.5;
  let q = p + bend * 60.0;
  let along = dot(q, vec2f(0.94, 0.34));
  let side = dot(q, vec2f(-0.34, 0.94));
  // Long bands, crossed by the fine ripples that give these clouds away.
  let sheet = smoothstep(0.3, 0.75, planar(q / 1300.0, 0.6).g * 0.6 + planar(vec2f(along / 1500.0, side / 260.0), 0.3).a * 0.4);
  let bands = planar(vec2f(along / 520.0, side / 52.0), 0.8).a;
  let ripples = planar(vec2f(along / 34.0, side / 190.0), 0.45).a;
  let fine = planar(vec2f(along / 300.0, side / 15.0), 0.2).g;
  // Bands are seen edge on far away; overhead the sheet is a faint gauze.
  let contrast = mix(1.0, 0.5, smoothstep(0.15, 0.6, dir.y));
  let ice = sheet * contrast * (0.12 + smoothstep(0.3, 0.8, bands * 0.5 + fine * 0.5) * (0.4 + 1.4 * smoothstep(0.35, 0.7, ripples)));
  let slant = min(1.0 / max(dot(normalize(at), dir), 0.12), 5.0);
  let toSun = 0.5 + 1.8 * exp(-2.0 * distance(dir.xz, normalize(frame.sun.xz)));
  return frame.sunlight * sunlit * vec3f(0.34, 0.8, 1.35) * ice * slant * toSun * 2.6e-5 * smoothstep(0.02, 0.1, dir.y);
}

/// Curtains of light between 95 and 260 km up, to the north.
fn aurora(dir: vec3f, noise: f32) -> vec3f {
  if (dir.y < 0.01) { return vec3f(0.0); }
  const STEPS = 18;
  var light = vec3f(0.0);
  for (var i = 0; i < STEPS; i++) {
    let share = (f32(i) + noise) / f32(STEPS);
    let height = 95.0 + 165.0 * share * share;
    let t = intersectShell(dir, height * 1000.0).y / 1000.0;
    let p = dir.xz * t;
    // The folds of two arcs, which drift and sway.
    let sway = planar(vec2f(p.x / 1400.0 + frame.time * 0.0006, frame.time * 0.0012), 0.35).ga - 0.5;
    let curl = planar(vec2f(p.x / 330.0 - frame.time * 0.0016, 0.3 + frame.time * 0.002), 0.75).ga - 0.5;
    let miss = p.y + vec2f(210.0, 420.0) + sway * 420.0 + curl * 110.0;
    let sheet = exp(-abs(miss) / vec2f(9.0, 14.0)) * vec2f(1.0, 0.7);
    if (sheet.x + sheet.y < 0.01) { continue; }
    // Rays follow the lines of the magnetic field, straight up, and run along the curtain.
    let rays = planar(vec2f(p.x / 95.0 + curl.x * 1.5 + frame.time * 0.004, frame.time * 0.006), 0.55).a;
    let patches = smoothstep(0.35, 0.65, planar(vec2f(p.x / 900.0 - frame.time * 0.0021, 0.7), 0.1).g);
    let bright = (sheet.x + sheet.y) * (0.15 + 1.7 * smoothstep(0.35, 0.75, rays)) * (0.15 + patches);
    let up = (height - 95.0) / 165.0;
    let color = vec3f(0.18, 1.0, 0.42) * exp(-up * 7.0) * smoothstep(0.0, 0.03, up)
      + vec3f(0.75, 0.12, 0.42) * 0.22 * exp(-up * 2.2) * smoothstep(0.05, 0.4, up)
      + vec3f(0.9, 0.15, 0.6) * 0.35 * exp(-sq(up / 0.02));
    // Steps grow with height, and rays cross curtains at a slant.
    light += bright * color * (0.3 + 2.0 * share);
  }
  return light * 0.026 * smoothstep(0.01, 0.12, dir.y);
}

/// `rare.x` is the strength of the noctilucent clouds, `rare.y` that of the aurora.
fn rareSky(dir: vec3f, noise: f32) -> vec3f {
  var light = vec3f(0.0);
  if (frame.rare.x > 0.0) { light += frame.rare.x * noctilucent(dir); }
  if (frame.rare.y > 0.0) { light += frame.rare.y * aurora(dir, noise); }
  return light;
}

/// Both as rough water mirrors them.
fn mirroredRare(dir: vec3f) -> vec3f {
  let low = sq(1.0 - dir.y) * smoothstep(0.0, 0.2, dir.y);
  let toSun = saturate(dot(dir.xz, normalize(frame.sun.xz)));
  let folds = 0.4 + 0.6 * sq(sin(7.0 * dir.x + 0.05 * frame.time));
  return frame.rare.x * vec3f(1.2, 2.6, 4.2) * 1e-3 * toSun * low * smoothstep(-0.3, -0.2, frame.sun.y)
    + frame.rare.y * vec3f(0.5, 2.6, 1.3) * 1e-3 * folds * smoothstep(0.1, 0.8, -dir.z) * low;
}
