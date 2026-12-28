// What all instrument panels share: where they are, their light, round instruments and lamps. Each has a file of its
// own (panel_*.wgsl) with `brow`, `panel` and `outside`. `DIALS` (centre, radius) and `LAMPS` are generated from
// src/cockpit.

/// Radius of the face and of the metal ring around it, relative to that of a dial.
const FACE = 1.05;
const RING = 1.2;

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

/// How far a place is from the middle of what is behind the pilot, where both ends of the panel meet.
fn fromBehind(x: f32) -> f32 { return radians(180.0) / (cockpit.tangent * cockpit.scale) - abs(x); }

/// Size of a pixel on the panel.
fn panelPixel() -> f32 { return cockpit.pixel / cockpit.scale; }

fn lit(normal: vec3f) -> vec3f {
  return cockpit.skylight * (0.65 + 0.35 * normal.y) + cockpit.sunlight * max(dot(normal, cockpit.sun), 0.0);
}

/// Light mirrored towards the pilot: bright sky above, dim cockpit below, and the sun.
fn mirrored(normal: vec3f, gloss: f32) -> vec3f {
  let r = reflect(vec3f(0.0, 0.0, -1.0), normal);
  let sky = cockpit.skylight * mix(0.12, 1.25, smoothstep(-0.25, 0.7, r.y));
  return sky + cockpit.sunlight * 2.5 * pow(max(dot(r, cockpit.sun), 0.0), gloss);
}

/// A globe that stays level while the aircraft turns around it. Its lower half goes from `near` the horizon to `far`.
fn horizonBall(q: vec2f, near: vec3f, far: vec3f) -> vec3f {
  let depth = sqrt(max(1.0 - dot(q, q), 0.0));
  let seen = vec3f(q, -depth);
  let height = dot(seen, cockpit.up);
  let aside = dot(seen, cockpit.side);
  let steepness = degrees(asin(clamp(height, -1.0, 1.0)));
  let blur = 90.0 * panelPixel() / DIALS[0].z;
  let sky = mix(vec3f(0.16, 0.42, 0.68), vec3f(0.07, 0.2, 0.42), smoothstep(0.0, 1.0, height));
  let earth = mix(near, far, smoothstep(0.0, 1.0, -height));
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
  return cockpit.lamplight * 0.75 * falloff(0.3, 0.75, cockpit.skylight.g);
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

/// Lays the round instruments and the lamps over the metal of a panel.
fn withInstruments(metal: vec3f, p: vec2f, soft: f32) -> vec3f {
  var color = metal;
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
    let bow = saturate((r - FACE) / (RING - FACE)) * 2.0 - 1.0;
    let ring = normalize(vec3f(outward * bow, 0.55));
    let metal = mirrored(ring, 40.0) * vec3f(0.62, 0.6, 0.57) + 0.02;
    var face = vec3f(0.028, 0.029, 0.031) * lit(vec3f(0.0, 0.0, 1.0)) + 0.012 * glowOfLamps();
    if (i == 0) { face = horizonBall(offset / dial.z, vec3f(0.42, 0.24, 0.11), vec3f(0.17, 0.09, 0.05)); }
    // The rim throws a shadow onto the face from above.
    face *= mix(0.3, 1.0, smoothstep(0.0, 0.16, FACE - r - 0.1 * outward.y));
    let within = mix(metal, face, falloff(FACE - fringe, FACE + fringe, r));
    color = mix(within, color, smoothstep(RING - fringe, RING + fringe, r));
  }
  return withLamps(color, p, soft);
}

fn withLamps(panel: vec3f, p: vec2f, soft: f32) -> vec3f {
  var color = panel;
  for (var i = 0; i < LAMP_COUNT; i++) {
    let offset = p - LAMPS[i];
    let r = length(offset) / 0.021;
    if (r > 6.0) { continue; }
    let on = cockpit.lamps[i];
    let tint = array(vec3f(1.0, 0.09, 0.04), vec3f(1.0, 0.45, 0.05), vec3f(0.95, 0.8, 0.3), vec3f(0.1, 0.5, 1.0))[i];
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
