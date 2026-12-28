// Arches and tunnels that the sea has worn through limestone. The heightfield is solid below its surface,
// so they are cut out of it, which costs nothing where a ray does not meet the rock around one.

// Shapes of the arches, one after the other: r = metres to the rock, negative within it, gba = the direction
// away from it. Across, up and along.
@group(0) @binding(82) var archField: texture_3d<f32>;

const ARCHES = 2;
// Not in the shader for most of the image, see plainSurfaceShader.
const EVERYTHING = true;

/// Half the width at the water, the height of the roof, half the length, and how far the way through bends aside.
fn archShape(i: i32) -> vec4f { return select(vec4f(56.0, 84.0, 70.0, 0.0), vec4f(42.0, 62.0, 150.0, 24.0), i == 1); }

/// Half the extent of `archField` across, its height, and half its length.
fn archExtent(i: i32) -> vec3f { return archShape(i).xyz * vec3f(1.9, 1.3, 1.15); }

/// The arch that a ray may pass through, or that is around `p` for no direction at all, or -1.
fn archAhead(p: vec3f, dir: vec3f) -> i32 {
  if (!EVERYTHING) { return -1; }
  for (var i = 0; i < ARCHES; i++) {
    let o = vec3f(frame.arches[i].x, -frame.altitude, frame.arches[i].y) - p;
    let aside = o - dir * max(dot(o, dir), 0.0);
    // Of a sphere that holds all of it.
    let bounds = 150.0 + 40.0 * f32(i);
    if (dot(aside, aside) < sq(bounds)) { return i; }
  }
  return -1;
}

/// Metres across and along the way through an arch.
fn archAxes(p: vec2f, i: i32) -> vec2f {
  let arch = frame.arches[i];
  let o = p - arch.xy;
  return vec2f(dot(o, vec2f(-arch.w, arch.z)), dot(o, arch.zw));
}

/// Metres to the walls and the roof around a point within an arch, negative in the rock, and the
/// direction away from them, across, up and along.
fn hollow(p: vec3f, i: i32) -> vec4f {
  let q = archAxes(p.xz, i);
  let at = vec3f(q.x, altitudeAt(p), q.y) / archExtent(i) * vec3f(0.5, 1.0, 0.5) + vec3f(0.5, 0.0, 0.5);
  let field = textureSampleLevel(archField, linearClamp, vec3f(at.xy, (clamp(at.z, 0.01, 0.99) + f32(i)) / f32(ARCHES)), 0.0);
  let inside = all(at == clamp(at, vec3f(0.0, -1.0, 0.0), vec3f(1.0)));
  return vec4f(select(-16.0, field.r, inside), field.gba);
}

/// Share of the sky that a point in an arch sees through its two mouths.
fn archSky(p: vec3f, i: i32) -> f32 {
  let shape = archShape(i);
  let mouths = (vec2f(shape.z) + vec2f(1.0, -1.0) * archAxes(p.xz, i).y) * 0.8 / shape.x;
  return 1.0 - 0.5 * dot(mouths / sqrt(1.0 + mouths * mouths), vec2f(1.0));
}

/// The same for anything in the air, which passes from the open into an arch.
fn skyAround(p: vec3f) -> f32 {
  let i = archAhead(p, vec3f(0.0));
  if (i < 0) { return 1.0; }
  let shape = archShape(i);
  let q = abs(vec3f(archAxes(p.xz, i), altitudeAt(p))) / shape.xzy;
  return mix(1.0, archSky(p, i), falloff(0.8, 1.3, q.x) * falloff(1.0, 1.25, q.y) * falloff(0.9, 1.3, q.z));
}

/// Height in metres of what is below `p`, negative under water: of the land, or of the water in an arch
/// that is `room` metres wide around `p`.
fn landAt(p: vec3f, room: f32) -> f32 {
  let height = landHeight(p);
  let arch = archAhead(p, vec3f(0.0));
  return select(height, min(height, -5.0), arch >= 0 && hollow(p, arch).x > room);
}
