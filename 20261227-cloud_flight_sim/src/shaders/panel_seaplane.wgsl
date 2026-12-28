// The panel of the seaplane: a dark binnacle on a light, padded dashboard, as in a sports car.

const TEAL = vec3f(0.03, 0.3, 0.36);
const APRICOT = vec3f(0.95, 0.36, 0.07);
/// Radius of the air vents.
const VENT = 0.066;

/// Height of the dashboard, with a hump over the instruments and a higher one over the angle of attack.
fn brow(x: f32) -> f32 {
  let s = abs(x);
  return 0.12 + 0.19 * falloff(0.36, 0.98, s) + 0.078 * falloff(0.1, 0.36, s) - 0.05 * smoothstep(1.0, 2.2, s);
}

/// The bonnet beyond the windscreen, and the slim frame of the canopy.
fn outside(p: vec2f, edge: f32, soft: f32) -> vec4f {
  // As an angle to the side and a steepness, which stay put while the field of view changes.
  let at = (p * cockpit.scale + cockpit.origin) * cockpit.tangent;
  let blur = soft * cockpit.scale * cockpit.tangent;
  let post = abs(at.x) - 0.79 - 0.5 * at.y - 1.1 * at.y * at.y;
  let across = clamp(post / 0.015, -1.0, 1.0);
  let rail = normalize(vec3f(across * sign(at.x), 0.2, 0.6));
  let strut = vec3f(0.035, 0.037, 0.04) * lit(rail) + mirrored(rail, 30.0) * 0.07;
  // The roof lies a hand above the pilot, and behind the seats is a padded wall.
  let overhead = vec2f(sin(at.x), -cos(at.x)) * 0.2 / max(at.y, 0.02);
  let roof = max(abs(overhead.x) - 0.31, -0.05 - overhead.y);
  let wall = 2.35 - 0.2 * at.y - abs(at.x);
  let shade = exp(4.0 * min(wall, max(roof, 0.02 - at.y)));
  let lining = vec4f(vec3f(0.36, 0.33, 0.285) * cockpit.skylight * (0.4 + 0.2 * shade), 1.0);
  let covered = max(falloff(-blur, blur, wall), falloff(-blur, blur + 0.003, roof) * step(0.02, at.y));
  let frame = falloff(0.015 - blur, 0.015 + blur, abs(post)) * step(at.y, 0.68);

  // The pilot sits on the left, so the nose lies to the right.
  let bonnet = (p - vec2f(0.17, -0.12)) / vec2f(1.12, 0.45);
  let far = length(bonnet);
  let cover = falloff(-soft, soft, (far - 1.0) * 0.4);
  let round = normalize(vec3f(bonnet.x * 0.9, 0.8, 0.35 - 0.8 * smoothstep(0.85, 1.0, far)));
  let crease = 1.0 - 0.25 * falloff(0.0, soft * 3.0, abs(far - 0.93));
  let paint = vec3f(0.6, 0.59, 0.56) * crease * lit(round) + mirrored(round, 50.0) * 0.16;
  // The foot of the windscreen is black.
  let base = vec4f(mix(vec3f(0.012) + cockpit.skylight * 0.02, paint * mix(0.5, 1.0, smoothstep(0.0, 0.06, edge)), smoothstep(-soft, soft, edge - 0.012)), 1.0);
  let below = max(cover, falloff(0.012 - soft, 0.012 + soft, edge));
  return mix(mix(base * below, vec4f(strut, 1.0), frame), lining, covered);
}

/// Coloured bands around the faces, with the angles that src/cockpit/seaplane.ts gives to the hands.
fn bands(i: i32, q: vec2f, r: f32, fringe: f32) -> vec4f {
  let turn = degrees(atan2(q.x, q.y));
  let part = (turn + 135.0) / 270.0;
  let ring = falloff(0.022, 0.022 + fringe, abs(r - 1.0));
  if (i == 1) {
    // From the green of easy flight to the red of the stall.
    let load = (95.0 - turn) / 75.0;
    let tint = mix(mix(vec3f(0.12, 0.62, 0.25), vec3f(0.95, 0.62, 0.08), step(0.62, load)), vec3f(0.9, 0.06, 0.03), step(0.95, load));
    let gap = min(abs(load - 0.62), abs(load - 0.95));
    return vec4f(tint, falloff(0.06, 0.06 + fringe, abs(r - 0.84)) * step(0.05, load) * step(load, 1.2) * smoothstep(0.012, 0.02, gap));
  }
  // Slow enough for the water, cruising, and faster than is good for it.
  if (i == 2) { return vec4f(mix(mix(vec3f(0.85), TEAL * 1.6, step(0.3, part)), APRICOT, step(0.8, part)), ring * step(0.125, part) * step(part, 0.9)); }
  if (i == 5) { return vec4f(mix(vec3f(0.12, 0.62, 0.25), mix(TEAL * 1.6, APRICOT, smoothstep(0.75, 1.0, part)), step(1.0 / 6.0, part)), ring * step(0.0, part) * step(part, 1.0)); }
  return vec4f(0.0);
}

fn panel(p: vec2f, edge: f32, soft: f32) -> vec3f {
  let s = abs(p.x);
  let side = sign(p.x);
  // Padding with a fine grain, light on the dashboard and dark around the instruments.
  let grain = 0.94 + 0.06 * cockpitHash(floor(p * 500.0));
  let roll = smoothstep(-0.07, 0.0, edge);
  let pod = max(edge + 0.028, s - 0.9 + 0.42 * smoothstep(-0.04, -0.4, p.y));
  let swell = normalize(vec3f(0.12 * side * smoothstep(0.9, 1.3, s) * falloff(2.0, 4.0, s), mix(0.15, 1.0, roll), 0.7));
  var color = vec3f(0.36, 0.33, 0.285) * grain * lit(swell);
  let seam = edge + 0.075;
  color *= 1.0 - 0.6 * falloff(0.002, 0.005, abs(seam));
  color = mix(color, APRICOT * 0.75 * lit(vec3f(0.0, 0.5, 0.8)), falloff(0.002, 0.004, abs(seam + 0.012)) * step(0.3, fract(p.x * 34.0)));

  // Air vents, which look like small turbines.
  let vent = p - vec2f(side * 1.12, 0.015);
  let r = length(vent) / VENT;
  let blade = 0.5 + 0.5 * sin(atan2(vent.y, vent.x) * 9.0 + r * 2.5);
  let collar = normalize(vec3f(vent / VENT * clamp((r - 0.89) * 9.0, -1.0, 1.0), 0.6));
  let grille = vec3f(0.02) + mirrored(normalize(vec3f(blade - 0.5, 0.4, 0.8)), 12.0) * 0.1 * blade * smoothstep(0.2, 0.32, r);
  color *= mix(0.45, 1.0, smoothstep(0.95, 1.35, length(vent + vec2f(0.0, 0.015)) / VENT));
  color = mix(color, mix(grille, mirrored(collar, 40.0) * vec3f(0.6, 0.57, 0.52), smoothstep(0.78, 0.8, r)), falloff(1.0, 1.0 + soft / VENT, r));

  if (pod < 0.03) {
    // A satin lip, and the shade that it throws into the binnacle.
    let depth = -pod;
    let bend = saturate(depth / 0.02) * 2.0 - 1.0;
    let outward = select(vec2f(side, 0.15), vec2f(0.0, 1.0), pod < edge + 0.0281);
    let lip = mirrored(normalize(vec3f(-outward * bend, 0.6)), 25.0) * vec3f(0.5, 0.46, 0.41);
    let inner = vec3f(0.07, 0.073, 0.075) * grain * lit(normalize(vec3f(0.0, 0.25 - 0.5 * p.y, 0.9))) * mix(0.35, 1.0, smoothstep(0.02, 0.1, depth));
    color *= mix(0.5, 1.0, smoothstep(0.0, 0.03, pod));
    color = mix(color, mix(lip, inner, smoothstep(0.018, 0.018 + soft, depth)), falloff(-soft, soft, pod));
  }

  for (var i = 0; i < DIAL_COUNT; i++) {
    let dial = DIALS[i];
    let q = (p - dial.xy) / dial.z;
    let r = length(q);
    if (r > 1.4) { continue; }
    let fringe = soft / dial.z;
    // Each face lies at the bottom of a cone, whose edge a thin light follows.
    color *= mix(0.4, 1.0, smoothstep(1.1, 1.4, length(q + vec2f(0.0, 0.06))));
    let cone = normalize(vec3f(-q, 0.9));
    let metal = vec3f(0.05, 0.052, 0.055) * lit(cone) + mirrored(cone, 18.0) * 0.12;
    let thin = (r - 1.075) / 0.014;
    let halo = cockpit.lamplight * (0.1 + 0.9 * falloff(0.3, 0.75, cockpit.skylight.g)) * exp(-thin * thin);
    var face = vec3f(0.014, 0.02, 0.024) * lit(vec3f(0.0, 0.0, 1.0)) + 0.012 * glowOfLamps();
    if (i == 0) { face = horizonBall(q, vec3f(0.015, 0.2, 0.25), vec3f(0.004, 0.05, 0.08)); }
    let band = bands(i, q, r, fringe);
    face = mix(face, band.rgb * (lit(vec3f(0.0, 0.0, 1.0)) * 0.7 + 0.7 * glowOfLamps() + 0.06), band.a);
    face *= mix(0.4, 1.0, smoothstep(0.0, 0.12, FACE - r - 0.08 * q.y));
    color = mix(color, metal + halo, falloff(1.15, 1.15 + fringe, r));
    color = mix(color, face, falloff(FACE - fringe, FACE + fringe, r));
  }
  // Darker towards the floor, where the text of the page is.
  return withLamps(color * mix(0.25, 1.0, smoothstep(-0.36, -0.14, p.y)), p, soft);
}
