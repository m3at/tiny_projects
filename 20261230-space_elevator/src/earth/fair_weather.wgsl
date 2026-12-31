// Fair weather in the trade winds, as one law for clouds near and far: where there is moisture, and the single clouds
// that it grows. The volumes around the anchor and the maps beyond read the same, so that nothing marks where one
// ends and the other begins. Lengths in kilometres.

/// Towards the west, as x east and y north.
const TRADE_WIND = vec2f(-0.966, 0.259);

/// From 0, dry, to 1, for a point on the sphere: clusters of all sizes, streets along the wind, and arcs around
/// pools of cold air that old showers have left, with nothing inside.
fn moistureAt(p: vec3f, footprint: f32) -> f32 {
  let broad = fractal(p + 3300.0, 230.0, footprint, 4);
  let bend = (fractalVector(p + 640.0, 90.0, footprint, 5) * 50.0 + fractalVector(p + 70.0, 24.0, footprint, 4) * 12.0);
  let at = (p + bend) / 88.0;
  let cell = vec3i(floor(at));
  var arc = 0.0;
  var dry = 0.0;
  for (var i = 0; i < 27; i++) {
    let o = cell + vec3i(i % 3, (i / 3) % 3, i / 9) - 1;
    let r = cellRandom(o);
    let radius = mix(0.1, 0.44, cellRandom(o + 91).x);
    let d = length(vec3f(o) + 0.15 + 0.7 * r - at);
    arc = max(arc, exp(-sq((d - radius) / 0.06)) * smoothstep(0.1, 0.25, radius) * smoothstep(-0.35, 0.5, cellRandom(o + 17).x + 1.6 * dot(vec3f(o) + 0.5 - at, cellRandom(o + 23) - 0.5)));
    dry = max(dry, smoothstep(radius, radius * 0.62, d));
  }
  // Across the wind.
  let lane = dot(p, vec3f(TRADE_WIND.y, 0.0, TRADE_WIND.x)) / 9.0 + 2.2 * fractal(p + 120.0, 70.0, footprint, 3);
  let street = cos(2.0 * PI * lane) * smoothstep(1.6, 0.5, footprint);
  let small = fractal(p + 5100.0, 30.0, footprint, 4);
  let m = max(0.38 + 1.5 * broad + 0.32 * arc * smoothstep(-0.25, 0.1, broad) - 0.5 * dry + 0.15 * street + 0.75 * small, 0.0);
  // Never so much that clouds would close to a sheet.
  return m / pow(1.0 + pow(m / 0.72, 4.0), 0.25);
}

struct Heap {
  centre: vec2f,
  // 0 if there is none.
  radius: f32,
  tower: f32,
  vigour: f32,
}

/// Populations, each with a cloud per cell of a grid at most: the larger, the rarer.
const HEAP_SPACING = array(13.0, 6.1, 2.6, 1.25);

/// The cloud that a cell has, unless it would be out of reach of a place, which is that many of its radii.
fn heapIn(cell: vec2i, population: i32, q: vec2f, reach: f32) -> Heap {
  var spacings = HEAP_SPACING;
  let spacing = spacings[population];
  let a = cellRandom(vec3i(cell, 11 + 12 * population));
  let b = cellRandom(vec3i(cell, 12 + 12 * population));
  let centre = (vec2f(cell) + 0.5 + (a.xy - 0.5) * 0.8) * spacing;
  // Few reach the size that they could.
  var least = array(0.8, 0.36, 0.16, 0.07);
  var most = array(2.7, 1.05, 0.46, 0.2);
  var powers = array(2.6, 1.7, 1.15, 0.9);
  var shares = array(0.85, 0.8, 0.85, 0.85);
  let largest = mix(least[population], most[population], b.x * b.x * b.x);
  // Moisture is laborious to find, and rarely needed: it never reaches 0.73.
  if (length(q - centre) > reach * largest || a.z > shares[population] * pow(0.73, powers[population])) {
    return Heap(centre, 0.0, 0.0, 0.0);
  }
  let m = moistureAt(sphereFromPlane(centre) * SPHERE_KM, 0.5);
  let strength = smoothstep(0.0, 0.25, shares[population] * pow(m, powers[population]) - a.z);
  if (strength <= 0.02) { return Heap(centre, 0.0, 0.0, 0.0); }
  let radius = largest * mix(0.6, 1.0, strength);
  // The small ones are flat scraps, on their way to dissolve.
  let scrap = population > 1;
  let tall = mix(0.35, 2.0, b.y * b.y) * select(1.0, 0.28, scrap) + select(0.0, 0.75, population == 0);
  let vigour = select(mix(0.7, 1.0, b.z * strength), mix(0.12, 0.42, b.z), scrap);
  return Heap(centre, radius, min(radius * tall * mix(0.6, 1.0, strength), 7.5), vigour);
}
