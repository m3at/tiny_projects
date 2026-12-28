// The instrument panel of the trainer. `DIALS` (centre, radius) is generated from cockpit/trainer.ts.

/// Radius of the face and of the metal ring around it, relative to that of a dial.
const FACE = 1.05;
const RING = 1.2;

/// Where the metal ends and the side of the cockpit begins.
const SIDE = 1.02;

/// The panel is bent around the pilot: +x is an angle to the right, and +y a height at distance 1.
/// Its unit follows the field of view, which widens with speed, so that it stays as large.
fn onPanel(screen: vec2f) -> vec2f {
  let s = screen * cockpit.tangent;
  let ray = cockpit.viewRight * s.x + cockpit.viewUp * s.y + cockpit.viewForward;
  let seen = vec2f(atan2(ray.x, -ray.z), ray.y / length(ray.xz)) / cockpit.tangent;
  return (seen - cockpit.origin) / cockpit.scale;
}

/// The reverse, as a position to clip.
fn panelPosition(at: vec2f) -> vec4f {
  let seen = (cockpit.origin + at * cockpit.scale) * cockpit.tangent;
  let ray = vec3f(sin(seen.x), seen.y, -cos(seen.x));
  let s = vec2f(dot(ray, cockpit.viewRight), dot(ray, cockpit.viewUp)) / cockpit.tangent;
  return vec4f(s.x / cockpit.aspect, s.y, 0.0, dot(ray, cockpit.viewForward));
}

/// Size of a pixel on the panel.
fn panelPixel() -> f32 { return cockpit.pixel / cockpit.scale; }

/// Height of the padded edge of the panel, which goes on along the sides.
fn brow(x: f32) -> f32 { return 0.385 - 0.16 * x * x / (1.0 + x * x); }

fn lit(normal: vec3f) -> vec3f {
  return cockpit.skylight * (0.65 + 0.35 * normal.y) + cockpit.sunlight * max(dot(normal, cockpit.sun), 0.0);
}

/// Light mirrored towards the pilot: bright sky above, dim cockpit below, and the sun.
fn mirrored(normal: vec3f, gloss: f32) -> vec3f {
  let r = reflect(vec3f(0.0, 0.0, -1.0), normal);
  let sky = cockpit.skylight * mix(0.12, 1.25, smoothstep(-0.25, 0.7, r.y));
  return sky + cockpit.sunlight * 2.5 * pow(max(dot(r, cockpit.sun), 0.0), gloss);
}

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

/// A globe that stays level while the aircraft turns around it.
fn horizonBall(q: vec2f) -> vec3f {
  let depth = sqrt(max(1.0 - dot(q, q), 0.0));
  let seen = vec3f(q, -depth);
  let height = dot(seen, cockpit.up);
  let aside = dot(seen, cockpit.side);
  let steepness = degrees(asin(clamp(height, -1.0, 1.0)));
  let blur = 90.0 * panelPixel() / DIALS[0].z;
  let sky = mix(vec3f(0.16, 0.42, 0.68), vec3f(0.07, 0.2, 0.42), smoothstep(0.0, 1.0, height));
  let earth = mix(vec3f(0.42, 0.24, 0.11), vec3f(0.17, 0.09, 0.05), smoothstep(0.0, 1.0, -height));
  var color = mix(earth, sky, smoothstep(-blur, blur, steepness) );
  let nearest = round(steepness / 10.0);
  let long = select(0.13, 0.26, i32(abs(nearest)) % 3 == 0);
  let mark = falloff(0.35, 0.35 + blur, abs(steepness - nearest * 10.0)) *
    step(abs(aside), long) * step(abs(nearest), 8.5);
  let line = falloff(0.7, 0.7 + blur, abs(steepness));
  color = mix(color, vec3f(0.93, 0.9, 0.82), max(mark * step(0.5, abs(nearest)), line));
  let normal = normalize(vec3f(q, depth + 0.35));
  return color * (lit(normal) + glowOfLamps() * 0.7) * mix(0.35, 1.0, smoothstep(0.0, 0.5, depth));
}

/// Small lamps behind the rim of every dial, which matter once the day gets dark.
fn glowOfLamps() -> vec3f {
  return vec3f(1.0, 0.62, 0.3) * 0.75 * falloff(0.3, 0.75, cockpit.skylight.g);
}

@fragment
fn panelFragment(in: FullViewVarying) -> @location(0) vec4f {
  let p = onPanel(in.screen);
  let soft = panelPixel();
  let edge = p.y - brow(p.x);
  if (edge > soft) { return outside(p, edge, soft); }
  let near = vec4f(panel(p, edge, soft), 1.0);
  if (edge < -soft) { return near; }
  return mix(near, outside(p, edge, soft), smoothstep(-soft, soft, edge));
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
    let puff = smoothstep(0.0, 0.12, 0.5 - max(quilted.x, quilted.y));
    color = mix(color, vec3f(0.17, 0.088, 0.05) * lit(vec3f(0.0, 0.5, 0.85)) * (0.45 + 0.55 * puff),
      smoothstep(-soft, soft, sheet));
  }
  // Shade below the edge, and towards the floor, where the text of the page is.
  color *= mix(0.3, 1.0, smoothstep(0.0, 0.08, -edge - pad)) * mix(0.25, 1.0, smoothstep(-0.34, -0.1, p.y));

  for (var i = 0; i < DIAL_COUNT; i++) {
    let dial = DIALS[i];
    let offset = p - dial.xy;
    // Shade around the ring.
    let below = vec2f(0.0, 0.012);
    let reach = dial.z * (RING + 0.16) + below.y;
    if (dot(offset, offset) > reach * reach) { continue; }
    let r = length(offset) / dial.z;
    let shade = length(offset + below) / dial.z;
    color *= mix(0.35, 1.0, smoothstep(RING - 0.03, RING + 0.16, shade));
    let fringe = soft / dial.z;
    if (r > RING + fringe) { continue; }
    let outward = offset / max(length(offset), 1e-4);
    // Rounded metal that falls away on both sides.
    let bow = clamp((r - FACE) / (RING - FACE), 0.0, 1.0) * 2.0 - 1.0;
    let ring = normalize(vec3f(outward * bow, 0.55));
    let metal = mirrored(ring, 40.0) * vec3f(0.62, 0.6, 0.57) + 0.02;
    var face = vec3f(0.028, 0.029, 0.031) * lit(vec3f(0.0, 0.0, 1.0)) + 0.012 * glowOfLamps();
    if (i == 0) { face = horizonBall(offset / dial.z); }
    // The rim throws a shadow onto the face from above.
    face *= mix(0.3, 1.0, smoothstep(0.0, 0.16, FACE - r - 0.1 * outward.y));
    let within = mix(metal, face, falloff(FACE - fringe, FACE + fringe, r));
    color = mix(within, color, smoothstep(RING - fringe, RING + fringe, r));
  }

  for (var i = 0; i < 3; i++) {
    let offset = p - LAMPS[i];
    let r = length(offset) / 0.021;
    if (r > 6.0) { continue; }
    let on = cockpit.lamps[i];
    let tint = array(vec3f(1.0, 0.09, 0.04), vec3f(1.0, 0.45, 0.05), vec3f(0.95, 0.8, 0.3))[i];
    let normal = normalize(vec3f(offset / 0.021, 0.8));
    let jewel = tint * (0.16 * lit(normal) + on * (1.1 - 0.5 * r)) + mirrored(normal, 50.0) * 0.12 + on * 0.25;
    let collar = mirrored(normalize(vec3f(-offset / 0.021, 0.7)), 30.0) * 0.4;
    color = mix(color, collar, falloff(1.35, 1.35 + soft / 0.021, r));
    color = mix(color, jewel, falloff(1.0, 1.0 + soft / 0.021, r));
    color += tint * on * 0.35 * exp(-r * 0.8);
  }
  return color;
}

@vertex
fn paintVertex(
  @builtin(vertex_index) i: u32, @builtin(instance_index) instance: u32,
  @location(0) ends: vec4f, @location(1) style: vec4f,
) -> StrokeVarying {
  // The second image is the shadow that a hand throws onto the face.
  let thrown = vec2f(-cockpit.sun.x * 0.006, -0.007);
  var out = stroke(i, instance, ends, style);
  out.position = panelPosition(out.at + f32(out.second) * thrown);
  return out;
}

@fragment
fn paintFragment(in: StrokeVarying) -> @location(0) vec4f {
  let soft = panelPixel();
  let distance = strokeDistance(in);
  if (in.second == 1u) {
    return vec4f(vec3f(0.0), 0.6 * falloff(-0.003, 0.006, distance));
  }
  let ink = mix(cockpit.ink, cockpit.warning, in.style.w);
  let light = lit(vec3f(0.0, 0.0, 1.0)) * 0.95 + glowOfLamps() + 0.08;
  let cover = falloff(-0.4 * soft, 0.8 * soft, distance);
  return vec4f(ink * light * in.style.z, 1.0) * cover;
}

struct CoverVarying {
  @builtin(position) position: vec4f,
  // 1 is the radius of the dial.
  @location(0) at: vec2f,
}

@vertex
fn coverVertex(@builtin(vertex_index) i: u32, @builtin(instance_index) instance: u32) -> CoverVarying {
  let dial = DIALS[instance];
  let at = (vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0) * FACE;
  return CoverVarying(panelPosition(dial.xy + at * dial.z), at);
}

/// Reflections on the cover glass of a dial.
@fragment
fn coverFragment(in: CoverVarying) -> @location(0) vec4f {
  let q = in.at;
  let r = length(q);
  if (r > FACE) { return vec4f(0.0); }
  let normal = normalize(vec3f(q * 0.42, 1.0));
  // A window's worth of sky in the upper half, cut off by the brow of the panel.
  let window = smoothstep(0.0, 0.03, q.y - 0.18 - 0.3 * q.x - 0.25 * q.x * q.x) * falloff(0.9, 1.02, r);
  let sky = cockpit.skylight * window * (0.05 + 0.05 * q.y);
  let glint = cockpit.sunlight * 0.8 * pow(max(dot(reflect(vec3f(0.0, 0.0, -1.0), normal), cockpit.sun), 0.0), 90.0);
  return vec4f(sky + glint, 0.0);
}
