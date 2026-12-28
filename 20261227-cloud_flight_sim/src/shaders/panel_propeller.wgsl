// The panel of the trainer: polished metal between leather, behind a painted cowling.

/// Where the metal ends and the side of the cockpit begins.
const SIDE = 1.02;

/// Height of the padded edge of the panel, which goes on along the sides.
fn brow(x: f32) -> f32 { return 0.385 - 0.16 * x * x / (1.0 + x * x); }

/// Aluminium polished in overlapping swirls. Each is brushed in circles, so it catches the light in
/// two opposite wedges that point to it.
fn engineTurned(p: vec2f) -> vec3f {
  let spacing = vec2f(0.062, 0.05);
  let toward = normalize(cockpit.sun.xy + vec2f(0.3, 0.6));
  // Every row lies over the one above, and every swirl over the one to its left, so the first one found
  // from the lower right is the one to see.
  let row = floor(p.y / spacing.y);
  var cell: vec2f;
  var q = vec2f(2.0);
  for (var i = 0; i < 9 && dot(q, q) > 1.0; i++) {
    let y = row + f32(i / 3 - 1);
    let shift = 0.5 * (y - 2.0 * floor(y * 0.5));
    cell = vec2f(floor(p.x / spacing.x - shift) + f32(1 - i % 3) + shift, y) + 0.5;
    q = (p - cell * spacing) / 0.0375;
  }
  let r = length(q);
  let aligned = dot(q / max(r, 1e-3), toward);
  let groove = 0.94 + 0.06 * sin(r * 32.0 + cockpitHash(cell) * 6.0);
  let light = (0.34 + 0.7 * pow(abs(aligned), 6.0) + 0.1 * exp(-r * r * 30.0)) * groove * mix(1.0, 0.72, smoothstep(0.9, 1.0, r));
  let flood = vec3f(1.0, 0.6, 0.28) * 0.09 * falloff(0.05, 0.3, cockpit.skylight.g);
  let shine = flood + cockpit.skylight * 0.8 + cockpit.sunlight * (0.15 + 0.5 * max(cockpit.sun.z, 0.0));
  return vec3f(0.52, 0.54, 0.56) * light * shine;
}

/// The cowling ahead, and the propeller, which is no more than a shimmer.
fn outside(p: vec2f, edge: f32, soft: f32) -> vec4f {
  let nose = (p - vec2f(0.0, -0.35)) * vec2f(0.72, 1.0);
  let far = length(nose) / 0.86;
  let cover = falloff(-soft, soft, (far - 1.0) * 0.86);
  var shimmer = vec4f(0.0);
  let hub = p - vec2f(0.0, 0.3);
  if (cover < 1.0 && dot(hub, hub) < 1.5 * 1.5) {
    let turn = atan2(hub.y, hub.x) * 1.5 + cockpit.time * 9.0;
    let blade = 0.5 + 0.5 * sin(turn * 2.0);
    let disc = falloff(1.42, 1.5, length(hub)) * (0.05 + 0.09 * blade * blade) * (0.4 + 0.6 * cockpit.power);
    shimmer = vec4f(vec3f(0.05) * disc, disc);
  }
  if (cover <= 0.0) { return shimmer; }
  // It curves down to both sides, and away from the pilot at its far end.
  let round = normalize(vec3f(p.x * 1.6, 0.75, 0.55 - 1.1 * smoothstep(0.8, 1.0, far)));
  let stripe = falloff(0.0, soft, abs(p.x) - 0.062 + 0.12 * (p.y - 0.38));
  let seam = 1.0 - 0.5 * falloff(0.001, 0.004, abs(far - 0.93));
  let paint = mix(vec3f(0.72, 0.71, 0.67), vec3f(0.55, 0.05, 0.035), stripe);
  let body = (paint * lit(round) + mirrored(round, 50.0) * 0.16) * seam *
    mix(0.55, 1.0, smoothstep(0.0, 0.05, edge));
  return mix(shimmer, vec4f(body, 1.0), cover);
}

fn panel(p: vec2f, edge: f32, soft: f32) -> vec3f {
  // Leather over the edge, then the metal below it.
  let pad = 0.05;
  if (edge > -pad) {
    let across = (edge + pad) / pad * 2.0 - 1.0;
    let normal = normalize(vec3f(0.0, across * 0.95, sqrt(max(1.0 - across * across, 0.05))));
    let creased = 0.9 + 0.1 * cockpitHash(floor(p * 420.0));
    let stitch = falloff(0.002, 0.004, abs(edge + pad * 0.8)) * step(0.35, fract(p.x * 42.0));
    let hide = vec3f(0.17, 0.085, 0.045) * creased + stitch * vec3f(0.3, 0.24, 0.15);
    return hide * lit(normal) + mirrored(normal, 14.0) * 0.035;
  }
  // A rounded sheet on a frame, with leather beside it.
  let sheet = roundedBox(p - vec2f(0.0, -0.4), vec2f(SIDE, 1.2), 0.06);
  var color = vec3f(0.0);
  if (sheet < -0.004) { color = engineTurned(p); }
  if (sheet > -0.012) {
    let bevel = smoothstep(-0.012, -0.004, sheet);
    color = mix(color, mirrored(normalize(vec3f(sign(p.x) * 0.7, 0.3, 0.7)), 20.0) * 0.45, bevel);
    let quilted = abs(fract(vec2f(p.x + p.y, p.x - p.y) * 5.0) - 0.5);
    // Behind the pilot, two hides are sewn together.
    let puff = smoothstep(0.0, 0.12, min(0.5 - max(quilted.x, quilted.y), 4.0 * fromBehind(p.x)));
    color = mix(color, vec3f(0.17, 0.088, 0.05) * lit(vec3f(0.0, 0.5, 0.85)) * (0.45 + 0.55 * puff),
      smoothstep(-soft, soft, sheet));
  }
  // Shade below the edge, and towards the floor, where the text of the page is.
  color *= mix(0.3, 1.0, smoothstep(0.0, 0.08, -edge - pad)) * mix(0.25, 1.0, smoothstep(-0.34, -0.1, p.y));
  return withInstruments(color, p, soft);
}
