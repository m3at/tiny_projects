// The hole that the aircraft leaves in the clouds: a tunnel along its path that opens just ahead of
// the nose, is rolled up by the pair of wingtip vortices, frays and closes.

struct Wake {
  // The path from a point ahead of the nose back in time, drifting with the wind. xyz is relative
  // to the camera; w is the age in seconds, or -1 at the point ahead.
  path: array<vec4f, WAKE_POINTS>,
  // Spheres around all that each run of WAKE_RUN segments affects; the radius is 0 past the end.
  bounds: array<vec4f, WAKE_RUNS>,
}

@group(0) @binding(59) var<storage, read> wake: Wake;

/// The part of some rays that passes near the path, and the segments they pass there, one per bit.
struct WakeReach {
  segments: vec4u,
  near: f32,
  far: f32,
}

struct Wash {
  // Where the air here came from, relative to where it is now.
  shift: vec3f,
  // Metres outside the wall of the tunnel.
  wall: f32,
  // How much of the cloud within the tunnel is gone.
  strength: f32,
  // Metres of tunnel towards the sun.
  sunward: f32,
  // Sine of the angle around the tunnel, 1 on the side of the sun.
  facing: f32,
}

fn wakeRadius(age: f32) -> f32 {
  if (age < 0.0) { return 15.0 * sqrt(1.0 - age * age); }
  return (15.0 + 23.0 * (1.0 - exp(-0.7 * age))) * (1.0 - smoothstep(4.0, 20.0, age));
}

/// Distance from the path at which the clouds are left alone.
fn wakeReach(age: f32) -> f32 { return wakeRadius(age) + 34.0; }

/// Where a ray enters and leaves a sphere; the second is negative on a miss.
fn throughSphere(dir: vec3f, centre: vec3f, radius: f32) -> vec2f {
  let middle = dot(centre, dir);
  let half = sq(radius) - dot(centre, centre) + middle * middle;
  if (half <= 0.0) { return vec2f(-1.0); }
  return vec2f(middle - sqrt(half), middle + sqrt(half));
}

/// For all rays within an angle of `spread` around `dir`.
fn wakeAlong(dir: vec3f, spread: f32) -> WakeReach {
  var reach = WakeReach(vec4u(0u), 1e9, 0.0);
  for (var run = 0u; run < WAKE_RUNS; run++) {
    let bound = wake.bounds[run];
    if (throughSphere(dir, bound.xyz, bound.w + length(bound.xyz) * spread).y <= 0.0) { continue; }
    var a = wake.path[run * WAKE_RUN];
    for (var i = run * WAKE_RUN; i < (run + 1u) * WAKE_RUN; i++) {
      let b = wake.path[i + 1u];
      let centre = (a.xyz + b.xyz) * 0.5;
      let hit = throughSphere(dir, centre,
        distance(a.xyz, b.xyz) * 0.5 + wakeReach((a.w + b.w) * 0.5) + length(centre) * spread);
      a = b;
      if (hit.y <= 0.0) { continue; }
      reach.near = min(reach.near, hit.x);
      reach.far = max(reach.far, hit.y);
      reach.segments[i / 32u] |= 1u << (i % 32u);
    }
  }
  return reach;
}

fn washAt(p: vec3f, segments: vec4u) -> Wash {
  var closest = WAKE_REACH;
  var offset = vec3f(0.0);
  var axis = vec3f(0.0);
  var age = 0.0;
  var nearest = 0u;
  for (var word = 0u; word < 4u; word++) {
    for (var bits = segments[word]; bits != 0u; bits &= bits - 1u) {
      let i = word * 32u + firstTrailingBit(bits);
      let a = wake.path[i];
      let ab = wake.path[i + 1u] - a;
      let q = p - a.xyz;
      let h = saturate(dot(q, ab.xyz) / max(dot(ab.xyz, ab.xyz), 1e-3));
      let across = q - ab.xyz * h;
      let gap = length(across);
      if (gap < closest) {
        closest = gap;
        offset = across;
        axis = ab.xyz;
        age = a.w + ab.w * h;
        nearest = i;
      }
    }
  }
  if (closest >= wakeReach(age) || age > WAKE_LIFE || dot(axis, axis) == 0.0) { return Wash(vec3f(0.0), WAKE_REACH, 0.0, 0.0, 0.0); }

  let fade = falloff(0.6, 1.0, closest / wakeReach(age));
  axis = normalize(axis);
  let right = trail[max(nearest, 1u) - 1u].right;
  let up = cross(right, axis);
  let radius = max(wakeRadius(age), 1.0);

  // Each vortex winds up the air around it, down between the two and up outside.
  let x = dot(offset, right);
  let y = dot(offset, up);
  let side = select(-1.0, 1.0, x > 0.0);
  let core = vec2f(abs(x) - 0.7 * radius, y);
  let turn = 3.2 * fade * (1.0 - exp(-max(age, 0.0) * 0.6)) * exp(-1.5 * dot(core, core) / sq(0.7 * radius));
  let turned = vec2f(core.x * cos(turn) + core.y * sin(turn), core.y * cos(turn) - core.x * sin(turn));
  let shift = right * side * (turned.x - core.x) + up * (turned.y - core.y);

  let sun = frame.light - axis * dot(frame.light, axis);
  let a = max(dot(sun, sun), 0.02);
  let b = dot(offset, sun);
  let disc = b * b - a * (dot(offset, offset) - radius * radius);
  let sunward = select(0.0, max(sqrt(max(disc, 0.0)) - b, 0.0) / a - max(-sqrt(max(disc, 0.0)) - b, 0.0) / a, disc > 0.0);
  return Wash(shift, length(vec2f(x, y * 1.25)) - radius, fade * falloff(10.0, WAKE_LIFE, age), min(sunward, 80.0),
    dot(offset, sun) / max(closest, 1.0));
}
