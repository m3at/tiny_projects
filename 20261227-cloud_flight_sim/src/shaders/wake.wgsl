// Traces of the aircraft on the water and the ground: its wake, shadow and reflection.

const WAKE_SECONDS = 20.0;

/// How strongly the aircraft presses on the water, by altitude and speed.
fn wash(altitude: f32, speed: f32) -> f32 {
  return falloff(4.0, WASH_ALTITUDE, altitude) * smoothstep(30.0, 260.0, speed);
}

struct SurfaceVarying {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
  // Points of the trail that belong to a wake: the first, and the one after the last.
  @location(1) @interpolate(flat) wake: vec2u,
}

@vertex
fn surfaceVertex(@builtin(vertex_index) i: u32) -> SurfaceVarying {
  let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var wake = vec2u(TRAIL_POINTS, 0u);
  for (var j = 0u; j < TRAIL_POINTS && trail[j].age < WAKE_SECONDS; j++) {
    if (wash(altitudeAt(trail[j].position), trail[j].speed) > 0.0) {
      wake = vec2u(min(wake.x, j), min(j + 1u, TRAIL_POINTS - 1u));
    }
  }
  return SurfaceVarying(vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), uv, wake);
}

struct Wake {
  // Share of the water that is covered in foam.
  foam: f32,
  // How much small ripples roughen the water.
  ruffle: f32,
  // Stirred not long ago, from 0 to 1.
  glow: f32,
}

fn wakeAt(p: vec3f, range: vec2u, footprint: f32) -> Wake {
  var nearest = 75.0;
  var found = TRAIL_POINTS;
  var part = 0.0;
  for (var i = range.x; i < range.y;) {
    let start = trail[i].position.xz;
    let toPoint = p.xz - start;
    // The trail cannot come close before this many more points, allowing for the wake's width.
    let gap = length(toPoint) - TRAIL_STRIDE - 20.0 - 3.0 * trail[i].age;
    if (gap > 0.0) {
      i += 1u + u32(gap / (TRAIL_STRIDE * 1.05));
      continue;
    }
    let along = trail[i + 1u].position.xz - start;
    let h = clamp(dot(toPoint, along) / max(dot(along, along), 1.0), 0.0, 1.0);
    let off = distance(toPoint, along * h);
    if (off < nearest) {
      nearest = off;
      found = i;
      part = h;
    }
    i++;
  }
  if (found == TRAIL_POINTS) { return Wake(0.0, 0.0, 0.0); }
  let newer = trail[found];
  let older = trail[found + 1u];
  let age = mix(newer.age, older.age, part);
  let speed = mix(newer.speed, older.speed, part);
  let strength = wash(altitudeAt(mix(newer.position, older.position, part)), speed);

  // Thrown aside at once, then spreading at the pace of small waves.
  let edge = 3.0 + 9.0 * (1.0 - exp(-age * speed / 20.0)) + 2.6 * age;
  let across = nearest / edge;
  let arrival = smoothstep(0.0, 0.02, age);
  let fade = strength * arrival * falloff(0.3, 1.0, age / WAKE_SECONDS);
  // The passing time makes a coordinate along the path that is continuous around bends.
  let drawnOut = vec3f((frame.time - age) * 3.0, nearest / 26.0, 0.35);
  let streak = textureSampleLevel(detailTile, linearRepeat, drawnOut, log2(max(footprint * 5.0, 1.0))).b;
  let arm = exp(-sq((across - 0.86) * 4.0)) * exp(-age * 0.08);
  let churn = falloff(0.35, 1.0, across) * exp(-age * 0.3) * smoothstep(0.3, 0.6, streak);
  let foam = fade * min(arm * (0.35 + 0.7 * streak) + 0.65 * churn, 0.78);
  let glow = exp(-age * 0.35) * (foam + 0.35 * fade * falloff(0.5, 1.0, across) * streak);
  return Wake(foam, fade * falloff(0.8, 1.15, across), glow);
}

/// How much of the view from `p` along `dir` the aircraft fills. `blur` widens its outline, in
/// metres per metre of distance.
fn aircraftCover(p: vec3f, dir: vec3f, blur: f32) -> f32 {
  let craft = trail[0];
  let away = craft.position - p;
  let near = dot(away, dir);
  if (near <= 0.0 || dot(away, away) - near * near > 150.0) { return 0.0; }
  let forward = normalize(craft.position - trail[1].position + vec3f(0.0, 0.0, 1e-4));
  let up = cross(craft.right, forward);
  // Where the ray crosses the plane of the wings.
  let steep = dot(dir, up);
  let q = dir * (dot(away, up) / select(min(steep, -0.05), max(steep, 0.05), steep >= 0.0)) - away;
  let side = abs(dot(q, craft.right));
  let ahead = dot(q, forward);
  let soft = 0.15 + blur * near;
  // The jet is longer.
  let size = mix(0.55, 1.0, craft.jet);
  let body = max(side - 0.8, abs(ahead) - 7.0 * size);
  let wing = max(side - 5.2, abs(ahead + 0.5 * side * size) - 1.9 * size + 0.16 * side);
  let tail = max(side - 2.6, abs(ahead + 5.6 * size + 0.4 * side) - 0.8);
  return falloff(-soft, soft, min(body, min(wing, tail))) * min(1.0, 2.5 / soft);
}
