// What the displays of both aircraft share: strokes, and the light that falls into the cockpit.

struct Cockpit {
  // Colour of the strokes, and of those that warn.
  ink: vec3f,
  // Width of the view relative to its height.
  aspect: f32,
  warning: vec3f,
  // Size of a pixel, where 1 is half the height of the view.
  pixel: f32,
  // Middle of the display, and its size. That of the glass is in the view, that of the panel in
  // front of the pilot.
  origin: vec2f,
  scale: f32,
  time: f32,
  // Directions relative to the aircraft: +x right, +y up, +z towards the pilot.
  sun: vec3f,
  // How much disturbs the electronics, from 0 to 1.
  disturbance: f32,
  up: vec3f,
  strokes: f32,
  // Horizontal, to the right of where the aircraft is heading.
  side: vec3f,
  power: f32,
  sunlight: vec3f,
  skylight: vec3f,
  // Colour of the small lamps that light the instruments at night.
  lamplight: vec3f,
  // Half the height of the view at a distance of 1.
  tangent: f32,
  // Warning lamps from 0 to 1: stall, pull up, assist off, and water in the tanks.
  lamps: vec4f,
  // Axes of the view, relative to the aircraft like the sun.
  viewRight: vec3f,
  viewUp: vec3f,
  viewForward: vec3f,
}

var<uniform> cockpit: Cockpit;

struct FullViewVarying {
  @builtin(position) position: vec4f,
  // 1 is half the height of the view.
  @location(0) screen: vec2f,
}

@vertex
fn fullView(@builtin(vertex_index) i: u32) -> FullViewVarying {
  let corner = vec2f(f32(i & 1u), f32(i >> 1u)) * 4.0 - 1.0;
  return FullViewVarying(vec4f(corner, 0.0, 1.0), corner * vec2f(cockpit.aspect, 1.0));
}

struct StrokeVarying {
  @builtin(position) position: vec4f,
  @location(0) at: vec2f,
  @location(1) @interpolate(flat) ends: vec4f,
  // Half the width at either end, brightness, and whether it warns.
  @location(2) @interpolate(flat) style: vec4f,
  // Share of all strokes that are drawn before this one, and whether this is its second image.
  @location(3) @interpolate(flat) order: f32,
  @location(4) @interpolate(flat) second: u32,
}

/// How far beyond a stroke its glow or its shadow reaches.
const STROKE_REACH = 0.014;

/// All but the position in the view, which depends on the display.
fn stroke(i: u32, instance: u32, ends: vec4f, style: vec4f) -> StrokeVarying {
  var out: StrokeVarying;
  let path = ends.zw - ends.xy;
  let along = select(vec2f(1.0, 0.0), normalize(path), dot(path, path) > 1e-12);
  let across = vec2f(-along.y, along.x);
  let corner = vec2f(f32(i & 1u), f32((i >> 1u) & 1u)) * 2.0 - 1.0;
  let reach = max(style.x, style.y) + STROKE_REACH;
  out.at = select(ends.xy, ends.zw, corner.x > 0.0) + (along * corner.x + across * corner.y) * reach;
  out.ends = ends;
  out.style = style;
  out.order = f32(instance) / cockpit.strokes;
  // From 4 on, corners belong to the second image.
  out.second = i >> 2u;
  return out;
}

/// Distance from the edge of a stroke, negative inside, in the units of the display.
fn strokeDistance(in: StrokeVarying) -> f32 {
  let path = in.ends.zw - in.ends.xy;
  let offset = in.at - in.ends.xy;
  let along = saturate(dot(offset, path) / max(dot(path, path), 1e-12));
  return length(offset - path * along) - mix(in.style.x, in.style.y, along);
}

fn roundedBox(at: vec2f, half: vec2f, corner: f32) -> f32 {
  let q = abs(at) - half + corner;
  return length(max(q, vec2f(0.0))) + min(max(q.x, q.y), 0.0) - corner;
}

/// 1 below `start`, easing to 0 at `end`.
fn falloff(start: f32, end: f32, x: f32) -> f32 { return 1.0 - smoothstep(start, end, x); }

fn cockpitHash(p: vec2f) -> f32 { return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453); }
