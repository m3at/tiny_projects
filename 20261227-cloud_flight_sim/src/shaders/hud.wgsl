// The head-up display of the fighter: strokes that a tube writes and a glass reflects.

@vertex
fn beamVertex(
  @builtin(vertex_index) i: u32, @builtin(instance_index) instance: u32,
  @location(0) ends: vec4f, @location(1) style: vec4f,
) -> StrokeVarying {
  // The far side of the glass reflects a faint second image.
  var out = stroke(i, instance, ends, style);
  let tick = floor(cockpit.time * 24.0);
  let jitter = vec2f(cockpitHash(vec2f(tick, 1.0)), cockpitHash(vec2f(tick, 2.0))) - 0.5;
  // Disturbances tear bands of the image sideways.
  let band = floor(ends.y * 9.0 + tick);
  let torn = step(0.72, cockpitHash(vec2f(band, tick))) * (cockpitHash(vec2f(tick, band)) - 0.5);
  let shift = jitter * (0.0007 + 0.004 * cockpit.disturbance) + vec2f(torn * 0.05 * cockpit.disturbance, 0.0);
  let at = out.at + shift + f32(out.second) * vec2f(0.004, 0.0105);
  let screen = cockpit.origin + at * cockpit.scale;
  out.position = vec4f(screen.x / cockpit.aspect, screen.y, 0.0, 1.0);
  return out;
}

/// The dark rim lets strokes stand out against white cloud, where light alone would drown.
@fragment
fn beamFragment(in: StrokeVarying) -> @location(0) vec4f {
  let soft = cockpit.pixel / cockpit.scale;
  let distance = max(strokeDistance(in), 0.0);
  let core = falloff(0.1 * soft, 1.2 * soft, distance);
  let glow = pow(max(1.0 - distance / STROKE_REACH, 0.0), 3.0);
  let ink = mix(cockpit.ink, cockpit.warning, in.style.w);

  // The beam draws one stroke after another, so brightness runs through them in a slow beat.
  let beat = 0.9 + 0.1 * cos(6.2832 * (in.order * 1.5 - cockpit.time * 0.7));
  let tick = floor(cockpit.time * 30.0);
  let flicker = 1.0 - (0.07 + 0.35 * cockpit.disturbance) * cockpitHash(vec2f(tick, 3.0));
  // Fine lines, and a dim bar that rolls up the glass every few seconds.
  let bar = fract(in.at.y * 0.6 - cockpit.time * 0.16);
  let rolling = 1.0 - 0.16 * smoothstep(0.0, 0.05, bar) * falloff(0.08, 0.16, bar);
  let grain = 0.92 + 0.16 * cockpitHash(floor(in.position.xy * 0.5) + tick);
  let strength = in.style.z * beat * flicker * rolling * grain * select(1.0, 0.09, in.second == 1u);

  let light = ink * (core + 0.12 * glow) + 0.22 * core * core;
  return vec4f(light, max(core, 0.42 * glow)) * strength;
}

/// The glass, its posts, and the hood that it stands on.
@fragment
fn glassFragment(in: FullViewVarying) -> @location(0) vec4f {
  let soft = cockpit.pixel / cockpit.scale;
  let p = (in.screen - cockpit.origin) / cockpit.scale;
  let taper = 0.76 - 0.05 * p.y;
  let glass = roundedBox(p - vec2f(0.0, 0.02), vec2f(taper, 0.63), 0.07);
  let inside = falloff(-soft, soft, glass);
  let post = max(abs(abs(p.x) - taper - 0.006) - 0.012, max(p.y - 0.12, -1.4 - p.y));
  let edge = falloff(0.0, 1.5 * soft, min(abs(glass) - 0.003, post));

  // The hood keeps to the bottom of the view, whatever the size of the glass.
  let q = in.screen - vec2f(cockpit.origin.x, 0.0);
  let shoulder = smoothstep(0.7, 1.6, abs(q.x));
  let hood = q.y - cockpit.origin.y + 0.74 + 0.14 * shoulder + 0.02 * q.x * q.x;
  let solid = falloff(-soft, soft, hood);

  // Coated glass takes some light, and a faint sheen runs across it.
  let sheen = 0.03 * inside * falloff(0.0, 0.25, abs(p.x * 0.6 + p.y * 0.8 - 0.42));
  var color = cockpit.ink * 0.015 * inside + sheen;
  var alpha = 0.12 * inside;
  color = mix(color, 0.09 * cockpit.skylight, edge);
  alpha = mix(alpha, 0.9, edge);

  // Dull black, lit along its rim.
  let rim = smoothstep(-0.02, 0.0, hood);
  let dull = (0.07 + 0.13 * rim) * cockpit.skylight + 0.05 * rim * cockpit.sunlight;
  color = mix(color, dull, solid);
  alpha = mix(alpha, 1.0, solid);
  return vec4f(color, alpha);
}
