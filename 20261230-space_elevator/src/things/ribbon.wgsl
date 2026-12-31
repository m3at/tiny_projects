// The ribbon: 1 m wide along z, all the way up. Far away it is much thinner than a pixel, so that its edges are
// not left to rasterization: a strip that is a pixel wider on either side knows how much of each pixel it covers.

const RIBBON_STEPS = 72u;

struct RibbonVarying {
  @builtin(position) position: vec4f,
  @location(0) p: vec3f,
  // Metres from the middle, level and square to the view. This is all that may be interpolated: widths in pixels
  // change along a strip, and would bend at the diagonals of its quads.
  @location(1) offset: f32,
  // How much of the width that is, from 0 for edge-on to 1.
  @location(2) @interpolate(flat, either) facing: f32,
}

@vertex
fn ribbonVertex(@builtin(vertex_index) vertex: u32) -> RibbonVarying {
  // Steps grow with the distance, upwards and downwards from the camera.
  let i = i32(vertex / 2u) - i32(RIBBON_STEPS);
  let edge = select(-1.0, 1.0, vertex % 2u == 1u);
  let reach = 0.4 * (pow(1.32, f32(abs(i))) - 1.0) * f32(sign(i));
  let y = clamp(reach, scene.ribbonFrom, scene.ribbonTo);
  let middle = vec3f(frame.origin.x, y, frame.origin.z);
  let toCamera = -middle.xz / max(length(middle.xz), 1e-4);
  var side = vec2f(-toCamera.y, toCamera.x);
  side *= select(-1.0, 1.0, side.y >= 0.0);
  let margin = 1.7 * max(length(middle), 0.05) * frame.pixelAngle;
  // Below a few pixels the plane of the ribbon does not matter; from near, it does.
  let p = middle + edge * (vec3f(0.0, 0.0, 0.5) + margin * vec3f(side.x, 0.0, side.y));
  return RibbonVarying(project(p), p, edge * (0.5 * side.y + margin), side.y);
}

/// The part of a tent, 2 pixels wide at its foot, that lies left of a place.
fn tentBefore(x: f32) -> f32 {
  let t = clamp(x, -1.0, 1.0);
  return 0.5 + t - 0.5 * t * abs(t);
}

@fragment
fn ribbonFragment(v: RibbonVarying) -> @location(0) vec4f {
  let distance = length(v.p);
  let pixel = distance * frame.pixelAngle;
  // In pixels: how far aside, and half the width.
  let across = v.offset / pixel;
  let half = 0.5 * v.facing / pixel;
  // Metres across the ribbon itself.
  let z = v.offset / max(v.facing, 0.05);
  // Not the share of a pixel's square, in which a slanted hairline would jump from one pixel to the next.
  let cover = saturate(tentBefore(across + half) - tentBefore(across - half));
  if (cover <= 0.0) { discard; }
  let view = -v.p / distance;
  let normal = vec3f(select(-1.0, 1.0, view.x > 0.0), 0.0, 0.0);
  let height = scene.height + v.p.y;

  // All of these repeat after 6400 m, see `MARKS` in things.ts. Layers of tape, woven: seen from near only, and a blur when it runs past.
  let run = abs(scene.passing) * 0.012;
  let blur = max(pixel / max(abs(view.x), 0.1), run);
  let strand = sin(z * 2.0 * PI / 0.02) * saturate(1.5 - 3.0 * pixel / 0.02);
  let weave = sin(height * 2.0 * PI / 0.032 + select(0.0, PI, fract(z / 0.04) > 0.5)) * saturate(1.5 - 3.0 * blur / 0.032);
  let tape = noise3(vec3f(z * 22.0, height * 0.04, 1.0));
  // Splices every 32 m: a band of brighter stitches.
  let place = (fract(height / 32.0 + 0.5) - 0.5) * 32.0;
  let splice = saturate((0.20 - abs(place)) / max(blur, 0.004) + 0.5) * saturate(0.4 / max(blur, 0.4));
  let hem = smoothstep(0.462, 0.470, abs(z)) * saturate(1.5 - 3.0 * pixel / 0.04);

  // It twists and sways a little over kilometres.
  let twist = (noise3(vec3f(0.0, (v.p.y - frame.origin.y) * 0.7e-3, 3.0)) - 0.5) * 0.10 * saturate(1.5 - pixel / 1.5);
  // From near it is graphite, and a little hollow, so that a narrow light runs along it.
  let close = smoothstep(0.5, 2.5, half);
  let n = normalize(normal + vec3f(0.0, weave * 0.03, z * 0.5 * close + twist + strand * 0.05 + (tape - 0.5) * 0.05));
  let sun = sunlightAt(v.p);
  // By night the ribbon is still in the sun high up, and in moonlight below.
  let towards = select(frame.moon, frame.sun, luminance(sun) > frame.moonlight * 1.5);
  // Its tapes twist and leave gaps, so that a part of the light comes out on the far side.
  let behind = dot(n, towards) * dot(n, view) < 0.0;
  let seen = select(view, vec3f(-view.x, view.y, view.z), behind);
  let h = normalize(seen + towards);
  // Smooth along the strands, so that the light spreads far along the ribbon and not much beside it.
  let level = normalize(cross(n, vec3f(0.0, 1.0, 0.0)));
  let slope = vec2f(h.y, dot(h, level)) / max(abs(dot(h, n)), 0.02);
  let facing = abs(dot(n, towards)) * select(1.0, 0.07, behind);
  let sharp = exp(-sq(slope.x / 0.16) - sq(slope.y / 0.24)) / (PI * 0.16 * 0.24);
  let wide = exp(-sq(slope.x / 0.55) - sq(slope.y / 0.42)) / (PI * 0.55 * 0.42);
  let lobe = (0.45 * sharp + 0.55 * wide) / max(sq(sq(dot(h, n))), 0.02);
  let nv = max(abs(dot(n, view)), 0.04);
  let f = (0.16 + 0.10 * splice + 0.05 * tape) + 0.8 * schlick(dot(seen, h));
  var light = sun * f * lobe * facing / (4.0 * nv * max(facing, 0.05)) * saturate(facing * 8.0);
  light += sun * facing * mix(0.022, 0.10, max(splice * 0.6, hem * 0.4)) / PI;
  let nvView = saturate(abs(dot(n, view)));
  light += environment(reflect(-view, n), 0.42) * (0.13 + 0.05 * tape + 0.05 * strand + 0.7 * schlick(nvView)) + irradiance(n) * 0.02 / PI;
  // Afar, carbon has a golden cast. Eyes and lenses spread the light of so thin a line, which makes it stand out.
  light /= 1.0 + close * luminance(light) / (0.03 * luminance(sun) + 1e-9);
  light *= mix(vec3f(1.0, 0.84, 0.60), vec3f(0.155, 0.158, 0.165), close) * mix(6.0, 1.0, smoothstep(0.0, 0.35, 2.0 * half));
  light += sun * close * facing * (0.10 * exp(-sq(slope.x / 0.7) - sq(slope.y / 0.07)) + 0.008 * exp(-sq(slope.x / 1.0) - sq(slope.y / 0.3)));
  // The light of a sun behind the Earth, along the edges, where no other falls on it.
  let dark = 1.0 - smoothstep(0.0, 0.02 * frame.sunlight, luminance(sun));
  light += lightFromBelow() * 0.55 * dark * smoothstep(0.470, 0.488, abs(z)) * saturate(2.0 - 4.0 * pixel / 0.02);
  // By night it is far brighter than all around: it keeps its colour instead of turning white.
  let thin = saturate(1.8 - 0.6 * half);
  let peak = max(light.r, max(light.g, light.b)) * min(2.0 * half, 1.0) * frame.exposure;
  light /= 1.0 + thin * peak / 2.2;
  // The lamps of the shaft and the lounge.
  let q = v.p - scene.climber;
  if (q.y > -1.6 && q.y < 2.7) { light = light * 0.06 + LAMP * lampLevel() * (0.16 + 0.1 * weave + 0.25 * splice + 0.06 * tape); }
  let below = -1.6 - q.y;
  let above = q.y - 8.2;
  light += LAMP * lampLevel() * (0.10 * exp(-max(below, 0.0) * 0.8) * step(0.0, below) + 0.16 * exp(-max(above, 0.0) * 0.35) * step(0.0, above));
  let air = airBefore(v.p);
  return vec4f((light * air.through + air.light) * frame.exposure, 1.0) * cover;
}
