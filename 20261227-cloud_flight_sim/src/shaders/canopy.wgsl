// Rain on the canopy, as the pilot sees it: beads that the airflow sweeps back once they are heavy enough.
// Every drop is a lens that shows a wide view of the scene upside down.

struct Canopy {
  // Axes of the aircraft.
  right: vec3f,
  up: vec3f,
  forward: vec3f,
  // Number of drops, of which the last ones are still growing or already shrinking.
  drops: f32,
  // How hard the air pulls at them, 1 at 100 m/s.
  wind: f32,
}

@group(0) @binding(112) var<uniform> canopy: Canopy;

struct DropVarying {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
  // Across and along its way, where the head is a disc with a radius of 1.
  @location(1) at: vec2f,
  // Steps in screen uv for a radian across and along.
  @location(2) @interpolate(flat) axes: vec4f,
  // Length of the tail, and opacity.
  @location(3) @interpolate(flat) shape: vec2f,
}

@vertex
fn dropVertex(@builtin(vertex_index) i: u32, @builtin(instance_index) index: u32) -> DropVarying {
  let id = f32(index);
  let own = hashDrop(vec2f(id, 7.0));
  // When a drop has run off, the next one falls elsewhere.
  let period = 0.7 + 1.8 * own.x;
  let clock = frame.time / period + own.y * 9.0;
  let place = hashDrop(vec2f(id, 11.0 + floor(clock) % 1024.0));
  let age = fract(clock);
  let running = max(age - 0.2 - 0.5 * own.z, 0.0) * period;

  let start = acos(1.0 - 1.4 * place.x);
  // The air is slowest around the nose, where it divides.
  let pull = 2.2 * canopy.wind * (0.25 + sin(start));
  let angle = start + pull * running * running;
  let speed = 2.0 * pull * running;
  let turn = 2.0 * PI * place.y + 0.03 * sin(40.0 * angle + 50.0 * place.z) * min(speed, 1.0);
  let outward = cos(turn) * canopy.right + sin(turn) * canopy.up;
  let position = cos(angle) * canopy.forward + sin(angle) * outward;
  let along = cos(angle) * outward - sin(angle) * canopy.forward;

  let size = mix(0.0022, 0.0075, place.z * place.z) * smoothstep(0.0, 0.05, age)
    * saturate((canopy.drops - id) / 200.0);
  let tail = 1.0 + min(0.05 * speed / max(size, 1e-4), 14.0);
  let corner = vec2f(f32(i & 1u), f32(i >> 1u));
  let at = vec2f(corner.x * 2.0 - 1.0, mix(-tail, 1.0, corner.y));
  let across = cross(along, position);
  let clip = project(position + (across * at.x + along * at.y) * size);
  let screen = clip.xy / clip.w * vec2f(0.5, -0.5) + 0.5;
  let perUnit = 0.5 * vec2f(1.0, -1.0) / vec2f(length(frame.right), length(frame.up));
  let axes = vec4f(
    vec2f(dot(across, normalize(frame.right)), dot(across, normalize(frame.up))) * perUnit,
    vec2f(dot(along, normalize(frame.right)), dot(along, normalize(frame.up))) * perUnit,
  );
  return DropVarying(clip, screen, at, axes, vec2f(tail, falloff(0.75, 1.0, age)));
}

@fragment
fn dropFragment(in: DropVarying) -> @location(0) vec4f {
  // Behind the head it narrows to a trickle.
  let behind = saturate(-in.at.y / in.shape.x);
  let slope = vec2f(in.at.x / mix(1.0, 0.3, sqrt(behind)), max(in.at.y, -behind));
  let rim = length(slope);
  let soft = fwidth(rim);
  let cover = (1.0 - smoothstep(1.0 - soft, 1.0, rim)) * (1.0 - behind) * in.shape.y;
  if (cover <= 0.0) { discard; }
  // The bloom is a blurred scene already, summed over its levels.
  let seen = in.uv - (in.axes.xy * slope.x + in.axes.zw * slope.y) * 0.35 * rim;
  let image = textureSampleLevel(bloom, linearClamp, seen, 0.0).rgb / 5.0;
  let light = develop(image * mix(1.15, 0.35, smoothstep(0.55, 1.0, rim)), in.uv);
  return vec4f(light, 1.0) * 0.9 * cover;
}
