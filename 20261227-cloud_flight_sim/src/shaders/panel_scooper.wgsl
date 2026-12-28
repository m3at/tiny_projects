// The flight deck of the water bomber, seen from the left seat: enamelled metal sheets under a padded shield,
// posts between the panes, and the bow ahead.

// Where one sheet of the panel ends and the next begins.
const CUTS = array<f32, 11>(-3.4, -2.4, -1.5, -0.86, -0.665, 0.42, 0.8, 0.95, 1.52, 2.4, 3.4);
/// Where the wall behind the seats begins on both sides.
const WALL = 3.4;

/// Height of the padded shield over the panel, which goes on as the sill of the side windows, up to the wall.
fn brow(x: f32) -> f32 { return select(0.385 - 0.09 * smoothstep(0.75, 1.5, abs(x - 0.4)), -1e3, abs(x) > WALL + 0.01); }

/// Light from small lamps under the shield, once the day gets dark.
fn flood(edge: f32) -> vec3f { return vec3f(1.0, 0.6, 0.3) * 0.32 * falloff(0.05, 0.35, cockpit.skylight.g) * exp(4.0 * edge); }

/// Enamel with the fine bumps of a brush, worn down to the metal in few places.
fn enamel(p: vec2f, normal: vec3f, edge: f32) -> vec3f {
  let grain = 0.94 + 0.12 * cockpitHash(floor(p * 560.0));
  return vec3f(0.29, 0.325, 0.32) * grain * (lit(normal) + 2.0 * flood(edge)) + mirrored(normal, 18.0) * 0.03;
}

/// Lays a slotted screw over a colour.
fn screw(under: vec3f, q: vec2f, seed: f32, soft: f32) -> vec3f {
  let r = length(q);
  let turn = seed * 6.3;
  let slot = falloff(0.0011, 0.0011 + soft, abs(q.x * cos(turn) + q.y * sin(turn)));
  let head = mirrored(normalize(vec3f(q / 0.007, 1.1)), 30.0) * 0.55 * (1.0 - 0.8 * slot);
  return mix(mix(under, under * 0.4, falloff(0.008, 0.012, r)), head, falloff(0.007, 0.007 + soft, r));
}

/// Lays a post between two panes over what is behind it. `x` is the distance from its middle.
fn post(under: vec4f, p: vec2f, x: f32, half: f32, soft: f32) -> vec4f {
  let cover = falloff(half - soft, half + soft, abs(x));
  if (cover <= 0.0) { return under; }
  let across = x / half;
  // A rounded profile with a flat strip that holds the glass.
  let normal = normalize(vec3f(across * 0.9, 0.15, sqrt(max(1.05 - across * across, 0.05))));
  let strip = smoothstep(0.45, 0.5, abs(across));
  let rivet = falloff(0.004, 0.0055, length(vec2f(abs(x) - 0.74 * half, (fract(p.y / 0.07) - 0.5) * 0.07)));
  let color = vec3f(0.13, 0.145, 0.15) * mix(0.75, 1.0, strip) * lit(normal) * (1.0 - 0.4 * rivet) + mirrored(normal, 16.0) * 0.03;
  return mix(under, vec4f(color, 1.0), cover);
}

/// The bow, off to the right of the pilot: a black hood between stripes and yellow flanks.
fn bow(p: vec2f, edge: f32, soft: f32) -> vec4f {
  let q = p - vec2f(0.34, 0.3);
  let far = length(q * vec2f(0.95, 3.6) / 0.95);
  let cover = falloff(-soft, soft, (far - 1.0) * 0.26);
  if (cover <= 0.0) { return vec4f(0.0); }
  let normal = normalize(vec3f(q.x * 1.1, 0.8, 0.5 - 1.0 * smoothstep(0.6, 1.0, far)));
  // What is parallel on the bow meets far ahead.
  let across = abs(q.x) + 0.9 * (q.y - 0.1);
  let fine = 2.0 * soft;
  var paint = mix(vec3f(0.014), vec3f(0.5, 0.02, 0.012), smoothstep(0.55 - fine, 0.55, across));
  paint = mix(paint, vec3f(0.72, 0.71, 0.67), smoothstep(0.59 - fine, 0.59, across));
  paint = mix(paint, vec3f(0.5, 0.02, 0.012), smoothstep(0.65 - fine, 0.65, across));
  paint = mix(paint, vec3f(0.95, 0.56, 0.01), smoothstep(0.68 - fine, 0.68, across));
  let seam = 1.0 - 0.4 * max(falloff(0.001, 0.004, abs(q.x)), falloff(0.004, 0.012, abs(far - 0.8)));
  let gloss = mix(0.05, 0.14, step(0.55, across));
  let color = (paint * lit(normal) * seam + mirrored(normal, 40.0) * gloss) * mix(0.5, 1.0, smoothstep(0.0, 0.05, edge));
  return vec4f(color, 1.0) * cover;
}

/// The wall behind the seats: ribbed enamel in the shade, with the way to the cabin.
fn bulkhead(p: vec2f, soft: f32) -> vec3f {
  let door = roundedBox(vec2f(fromBehind(p.x), p.y + 2.0), vec2f(0.46, 2.95), 0.2);
  let rib = fract(p.y / 0.3) - 0.5;
  let bend = falloff(0.05, 0.08, abs(rib)) * sign(rib) * smoothstep(0.1, 0.12, door);
  let frame = clamp((door - 0.03) / 0.03, -1.0, 1.0);
  let rim = 1.0 - smoothstep(0.8, 1.0, abs(frame));
  let normal = normalize(vec3f(0.0, 0.7 * bend * (1.0 - rim) + 0.5 * frame * rim, -1.0));
  let light = 0.9 * smoothstep(-1.2, 0.6, p.y) * smoothstep(0.0, 0.05, abs(p.x) - WALL);
  let cabin = vec3f(0.025) * cockpit.skylight * smoothstep(-1.0, 0.8, p.y);
  return mix(cabin, enamel(p, normal, -0.3) * light, smoothstep(-soft, soft, door));
}

fn outside(p: vec2f, edge: f32, soft: f32) -> vec4f {
  var color = vec4f(0.0);
  if (p.y < 0.62) { color = bow(p, edge, soft); }
  // The posts lean outwards, as the panes slope towards the pilot.
  let rise = p.y - 0.385;
  color = post(color, p, p.x - 0.67 - 0.2 * rise, 0.034, soft);
  color = post(color, p, p.x + 0.98 + 0.3 * rise, 0.042, soft);
  color = post(color, p, p.x - 1.85 - 0.3 * rise, 0.042, soft);
  color = post(color, p, abs(p.x) - 2.6 - 0.1 * rise, 0.05, soft);
  if (abs(p.x) > WALL - soft) { color = mix(color, vec4f(bulkhead(p, soft), 1.0), smoothstep(-soft, soft, abs(p.x) - WALL)); }
  // The compass on the middle post.
  let c = p - vec2f(0.785, 0.97);
  let housing = roundedBox(c, vec2f(0.073, 0.05), 0.018);
  if (housing < soft) {
    let window = roundedBox(c, vec2f(0.056, 0.031), 0.008);
    let round = c.x / 0.064;
    let shell = vec3f(0.03) * lit(normalize(vec3f(round, 0.4, 1.0))) + mirrored(normalize(vec3f(round * 0.8, c.y * 12.0, 1.0)), 20.0) * 0.04;
    let drum = vec3f(0.02) * lit(vec3f(round, 0.0, 1.0)) * sqrt(max(1.0 - round * round, 0.0)) + 0.01 * glowOfLamps();
    color = mix(color, vec4f(mix(shell, drum, falloff(-soft, soft, window)), 1.0), falloff(-soft, soft, housing));
  }
  // The edge of the overhead panel.
  let above = p.y - 1.64 + 0.36 * smoothstep(0.2, 2.6, abs(p.x - 0.1));
  if (above > -soft) {
    let roll = saturate(above / 0.05);
    let normal = normalize(vec3f(0.0, -1.0 + roll, 0.3 + roll));
    color = mix(color, vec4f(vec3f(0.09, 0.1, 0.105) * lit(normal) + 0.4 * flood(-0.3) * roll, 1.0), falloff(-soft, soft, -above));
  }
  return color;
}

fn panel(p: vec2f, edge: f32, soft: f32) -> vec3f {
  let pad = 0.052;
  if (edge > -pad) {
    // Black vinyl, whose lower lip shades the instruments.
    let across = (edge + pad) / pad * 2.0 - 1.0;
    let normal = normalize(vec3f(0.0, across * 0.95, sqrt(max(1.0 - across * across, 0.05))));
    let creased = 0.85 + 0.3 * cockpitHash(floor(p * 380.0));
    return vec3f(0.028, 0.029, 0.031) * creased * lit(normal) + mirrored(normal, 9.0) * 0.022;
  }
  // Sheets side by side, each with its own screws.
  var left = CUTS[0];
  var right = CUTS[1];
  for (var i = 1; i < 10; i++) {
    if (p.x > CUTS[i]) { left = CUTS[i]; right = CUTS[i + 1]; }
  }
  let foot = -0.235;
  let head = brow(p.x) - pad - 0.004;
  let middle = 0.5 * vec2f(left + right, foot + head);
  let half = 0.5 * vec2f(right - left, head - foot) - 0.0035;
  let q = p - middle;
  let sheet = roundedBox(q, half, 0.014);
  // Where it is bevelled, it faces away from its middle.
  let outward = select(vec2f(0.0, sign(q.y)), vec2f(sign(q.x), 0.0), half.x - abs(q.x) < half.y - abs(q.y));
  let bevel = smoothstep(-0.006, -0.001, sheet);
  let normal = normalize(vec3f(outward * bevel * 0.9, 1.0));
  var color = mix(enamel(p, normal, edge), vec3f(0.004), smoothstep(-soft, soft, sheet));
  // Rubbed bare along the edges.
  let chipped = bevel * step(0.8, cockpitHash(floor(p * 90.0)));
  color = mix(color, mirrored(normal, 20.0) * 0.35, 0.6 * chipped * step(sheet, 0.0));
  let corner = abs(q) - half + 0.02;
  color = screw(color, corner, cockpitHash(middle + sign(q)), soft);
  color = screw(color, vec2f(corner.x, q.y), cockpitHash(middle + sign(q.x)), soft);

  // Breakers beside the pilot, and rows of toggles.
  if (p.x < -0.9 && p.x > -1.4 && p.y < 0.18 && p.y > -0.12) {
    let cell = (fract(p / 0.05) - 0.5) * 0.05;
    let r = length(cell) / 0.0135;
    let cap = mirrored(normalize(vec3f(cell / 0.0135, 0.9)), 20.0) * 0.06 + vec3f(0.006);
    let white = vec3f(0.45, 0.44, 0.4) * (lit(vec3f(0.0, 0.0, 1.0)) + flood(edge));
    color *= mix(0.4, 1.0, smoothstep(0.9, 1.5, r));
    color = mix(color, mix(white, cap, smoothstep(0.52, 0.6, r)), falloff(1.0, 1.0 + soft / 0.0135, r));
  }
  if (abs(p.y + 0.175) < 0.032 && abs(abs(p.x) - 0.63) < 0.16) {
    let place = floor(p.x / 0.064);
    let at = vec2f((fract(p.x / 0.064) - 0.5) * 0.064, p.y + 0.175);
    let up = select(-1.0, 1.0, cockpitHash(vec2f(place, 3.0)) > 0.35);
    let nut = length(at) / 0.012;
    color *= mix(0.5, 1.0, smoothstep(0.012, 0.02, length(at)));
    color = mix(color, mirrored(normalize(vec3f(at / 0.012, 0.8)), 30.0) * 0.4, falloff(1.0, 1.0 + soft / 0.012, nut));
    let along = clamp(at.y * up, 0.0, 0.026);
    let off = at - vec2f(0.0, along * up);
    let thick = 0.0035 + 0.09 * along;
    color = mix(color, mirrored(normalize(vec3f(off / thick, 0.7)), 40.0) * 0.8, falloff(1.0, 1.0 + soft / thick, length(off) / thick));
  }

  // Shade below the shield, and towards the floor, where the text of the page is.
  color *= mix(0.45, 1.0, smoothstep(0.0, 0.05, -edge - pad)) * mix(0.3, 1.0, smoothstep(-0.36, -0.17, p.y));
  // What this machine is for has a warning stripe around it.
  let tank = p - DIALS[8].xy;
  let round = length(tank) / DIALS[8].z;
  let hazard = mix(vec3f(0.012), vec3f(0.8, 0.45, 0.01), smoothstep(-0.05, 0.05, sin(20.0 * atan2(tank.y, tank.x) + 9.0 * round)));
  color = mix(color, hazard * (lit(vec3f(0.0, 0.0, 1.0)) + flood(-0.1)), falloff(1.32, 1.33, round));
  return withInstruments(color, p, soft);
}
