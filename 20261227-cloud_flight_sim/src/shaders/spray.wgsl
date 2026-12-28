// Mist that a low pass throws up from the water: two rows of puffs along the trail, drawn together
// with the aircraft.

@group(0) @binding(40) var surfaceDistance: texture_2d<f32>;
@group(0) @binding(41) var<storage, read> ambient: Ambient;

struct SprayVarying {
  @builtin(position) position: vec4f,
  @location(0) corner: vec2f,
  // Relative to the camera.
  @location(1) at: vec3f,
  @location(2) @interpolate(flat) opacity: f32,
  @location(3) @interpolate(flat) age: f32,
  @location(4) @interpolate(flat) sunlight: vec3f,
  // Position across, above and along the path, the last by when the aircraft passed.
  @location(5) flow: vec3f,
  // Whether the pattern moves too fast to be seen as anything but streaks.
  @location(6) @interpolate(flat) blurred: u32,
}

@vertex
fn sprayVertex(@builtin(vertex_index) i: u32, @builtin(instance_index) puff: u32) -> SprayVarying {
  var out: SprayVarying;
  out.position = vec4f(0.0, 0.0, -1.0, 1.0);
  let stretch = puff / (2u * SPRAY_PUFFS);
  let newer = trail[stretch];
  let older = trail[stretch + 1u];
  let path = newer.position - older.position;
  let along = (f32(puff / 2u % SPRAY_PUFFS) + 0.5) * SPRAY_SPACING / max(length(path), 1e-3);
  let age = mix(older.age, newer.age, along);
  if (along > 1.0 || age > SPRAY_SECONDS) { return out; }
  let origin = older.position + path * along;
  let speed = mix(older.speed, newer.speed, along);
  let strength = wash(altitudeAt(origin), speed);
  if (strength <= 0.0) { return out; }

  // The moment it was thrown up never changes, so it serves as the seed. Next to the aircraft a
  // different puff takes each place in every frame, so there they have to look alike.
  let side = f32(puff % 2u) * 2.0 - 1.0;
  let passed = frame.time - age;
  let seed = passed * vec3f(97.0, 9.0, 143.0) + side * vec3f(1.0, 2.0, 4.0);
  let random = 0.5 + 0.5 * sin(seed) * vec3f(1.0, 1.6, 1.0) * (1.0 - 0.85 * exp(-3.0 * age));
  let outward = normalize(vec2f(-path.z, path.x) + 1e-5) * side;
  // It is at its fiercest within two lengths of the aircraft.
  let burst = 1.0 - exp(-(age * speed + 6.0) / 11.0);
  let reach = 3.5 + (6.0 + 7.0 * random.x) * burst + 1.5 * age;
  let level = origin.xz + outward * reach + frame.wind * age * 0.6;
  let sea = -frame.altitude - dot(level, level) / (2.0 * EARTH_RADIUS);
  if (landAt(vec3f(level.x, sea, level.y), 0.0) > 0.0) { return out; }
  let radius = (1.6 + 4.5 * burst + 1.3 * age) * (0.7 + 0.6 * random.z);
  let fresh = exp(-1.5 * age);
  // Heaves slowly along the path, with only a little scatter from puff to puff.
  let heave = 0.5 + 0.3 * sin(passed * 13.0 + side) + 0.2 * sin(passed * 31.0);
  let height = strength * (6.0 + 7.0 * heave + 3.0 * random.y) * burst;
  let centre = vec3f(level.x, sea + height, level.y);

  let distance = length(centre);
  let toCamera = -centre / distance;
  let right = normalize(cross(vec3f(0.0, 1.0, 0.0), toCamera));
  let corner = vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0;
  let offset = corner.x * right + corner.y * cross(toCamera, right) * (1.7 + 0.3 * fresh);
  // Smeared by the camera's own motion over the frame. Close by, always enough to make a sheet.
  let blurred = distance < 45.0 + 60.0 * random.x;
  let ahead = normalize(path);
  let motion = select(frame.motion, ahead * max(length(frame.motion), SPRAY_SPACING * 1.5), blurred);
  let smear = motion * 0.5 * clamp(dot(offset, normalize(motion + 1e-5)) * 2.0, -1.0, 1.0);
  let spread = offset * radius + smear;
  out.at = centre + spread;
  out.flow = vec3f(dot(level + spread.xz - origin.xz, outward), height + spread.y,
    (passed + dot(spread, ahead) / speed) * 60.0);
  out.blurred = u32(blurred);
  out.position = project(out.at);
  out.corner = corner;
  out.age = age;
  // Puffs dissolve before they reach the lens.
  out.opacity = min(strength * 1.6, 1.0) * smoothstep(0.0, 14.0, age * speed) * exp(-0.5 * age) *
    falloff(0.6, 1.0, age / SPRAY_SECONDS) * smoothstep(radius * 0.4, radius * 1.6 + 2.0, distance) *
    radius / (radius + 0.25 * length(frame.motion));
  out.sunlight = directLight(0.0) * cloudShadow(centre);
  return out;
}

@fragment
fn sprayFragment(in: SprayVarying) -> @location(0) vec4f {
  let radial = dot(in.corner, in.corner);
  if (radial >= 1.0) { discard; }

  // Jets of droplets at first, drawn out upwards, that turn into drifting mist.
  let fresh = exp(-1.5 * in.age);
  let squeeze = mix(0.8, 0.35, fresh);
  let world = in.at + vec3f(frame.worldCamera.x, frame.altitude, frame.worldCamera.y);
  let blurred = in.blurred == 1u;
  let at = select(world, in.flow, blurred) * vec3f(1.0, squeeze, 1.0) / 32.0;
  let coarse = textureSampleLevel(detailTile, linearRepeat, at, 0.0).r;
  let dense = (1.0 - radial) * 1.1 + (0.6 * coarse - 0.66) * 3.0;
  // Not even the densest detail would make this visible.
  if (dense < -1.2) { discard; }
  let finer = select(world.xzy * vec3f(1.0, 1.0, squeeze), in.flow.yxz * vec3f(0.7, 0.7, 0.35), blurred) / 8.0;
  let detail = textureSampleLevel(detailTile, linearRepeat, finer, 0.0).r;
  let shape = 0.6 * coarse + 0.4 * detail;
  let body = dense + 1.2 * detail;
  let height = altitudeAt(in.at);
  let ndc = vec2f(dot(in.at, frame.right) / dot(frame.right, frame.right), -dot(in.at, frame.up) / dot(frame.up, frame.up));
  let uv = clamp(ndc / dot(in.at, frame.forward) * 0.5 + 0.5, vec2f(0.0), vec2f(0.9999));
  let behind = textureLoad(surfaceDistance, vec2u(uv * frame.size), 0).r - length(in.at);
  let alpha = in.opacity * smoothstep(0.0, 1.3, body) * falloff(0.6, 1.0, radial) * smoothstep(-0.5, 2.0, height) * smoothstep(-1.0, 2.0, behind);
  if (alpha < 0.004) { discard; }

  let dir = normalize(in.at);
  let mu = dot(dir, frame.light);
  let facing = normalize(in.corner.x * frame.right + in.corner.y * frame.up - dir * sqrt(1.0 - radial));
  let lit = 0.45 + 0.55 * dot(facing, frame.light) + 0.7 * (shape - 0.5);
  // Thin mist glows when the sun is behind it.
  let glow = henyeyGreenstein(mu, 0.75) * (1.0 - 0.6 * alpha);
  var color = in.sunlight * (max(lit, 0.08) / PI * 0.8 + glow * 0.6) + ambient.sky * (0.55 + 0.25 * shape);
  color += frame.night * (lampLight(in.at) * 0.25 + PLANKTON * 0.018 * fresh * exp(-0.12 * height));
  // Droplets make a rainbow around the point opposite the sun.
  let bow = degrees(acos(clamp(-mu, -1.0, 1.0)));
  let band = (bow - vec3f(42.0, 41.0, 39.9)) / 0.8;
  color += in.sunlight * 0.05 * fresh * exp(-band * band);
  return vec4f(color, 1.0) * alpha;
}
