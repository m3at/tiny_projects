// Where the islands are, and the landmarks on them that others have to find. Mirrored in
// render/islands.ts, for whatever the CPU places on them.

const ISLAND_SPACING = 15000.0;

const ATOLL = 0u;
const RIDGES = 1u;
const VOLCANO = 2u;
const KARST = 3u;

struct Island {
  centre: vec2f,
  // Typical distance from there to the shore; 0 when the cell is empty.
  radius: f32,
  kind: u32,
  // Compass direction (radians, 0 towards -z, clockwise) of the sheltered bay that people settle on, or
  // of the first lava flow.
  harbour: f32,
  // Four more random numbers that shape it.
  seed: vec4f,
}

/// Where the arches (arches.wgsl) of a karst are: xz of the middle, and the direction through it. The first is a
/// gate at the edge of the field, the second leads through a ridge.
fn archOf(island: Island, i: i32) -> vec4f {
  let bearing = island.harbour + 2.6 * f32(i);
  let through = bearing + 0.9 + 0.3 * f32(i);
  return vec4f(island.centre + island.radius * (1.25 - 0.78 * f32(i)) * vec2f(sin(bearing), -cos(bearing)), sin(through), -cos(through));
}

fn islandIn(cell: vec2i) -> Island {
  // The one volcano that has its place: ahead of where the flight begins.
  if (all(cell == vec2i(-2, -2))) { return Island(vec2f(-17600.0, -16400.0), 3500.0, VOLCANO, 2.2, vec4f(0.5)); }
  let h = hash22(cell, 7);
  if (h.w > 0.62) { return Island(); }
  let g = hash22(cell, 8);
  let centre = (vec2f(cell) + 0.5 + (h.xy - 0.5) * 0.62) * ISLAND_SPACING;
  if (g.x >= 0.34 && g.z > 0.92) { return Island(centre, mix(2900.0, 3700.0, h.z), VOLCANO, 2.0 * PI * g.w, g); }
  let radius = mix(1300.0, 3600.0, h.z * h.z);
  if (g.x >= 0.34 && radius < 1350.0) { return Island(centre, mix(1500.0, 1950.0, g.y), KARST, 2.0 * PI * g.w, g); }
  return Island(centre, radius, select(RIDGES, ATOLL, g.x < 0.34), 2.0 * PI * g.w, g);
}
