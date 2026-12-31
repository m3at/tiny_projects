// Weather over the hemisphere around the anchor in March, as maps: in r how much of the sky low clouds cover, in g how
// high deep clouds reach (1 is 17 km), in b cirrus, and in a whether low clouds are heaps (0) or sheets (1).
//
// Storms are twirls of the sphere: noise that is looked up at the place that the air came from is drawn out into
// filaments around them.

struct Weather {
  origin: vec2u,
  // The last one never changes, and has the clouds around those of cumulus.wgsl one by one. After it comes the picture
  // of planet_bake.wgsl.
  layer: u32,
  // Days, for how far the systems have moved.
  days: f32,
  // Texels across the whole map.
  size: f32,
}

var<uniform> weather: Weather;
var weatherOut: texture_storage_2d<rgba8unorm, write>;

struct Storm {
  // Longitude and latitude in degrees, radius in kilometres, and turns of the air near the centre.
  place: vec2f,
  radius: f32,
  turns: f32,
}

const STORMS = array(
  Storm(vec2f(152.0, 43.0), 1500.0, 0.3), Storm(vec2f(33.0, 50.0), 1500.0, 0.3), Storm(vec2f(18.0, -50.0), 1700.0, 0.34),
  Storm(vec2f(83.0, -49.0), 2100.0, 0.38), Storm(vec2f(141.0, -50.0), 1700.0, 0.34));
const STORM_COUNT = 5;
/// A tropical cyclone, east of Mauritius.
const CYCLONE = Storm(vec2f(66.0, -17.5), 330.0, 1.35);
/// Weak ones over the Arabian Sea and east of Africa, for the evening.
const LOWS = array(Storm(vec2f(54.0, -9.5), 700.0, 1.7), Storm(vec2f(60.0, 11.5), 560.0, 1.4));

fn fromDegrees(place: vec2f) -> vec3f {
  let l = radians(place.x - ANCHOR_LONGITUDE);
  let p = radians(place.y);
  return vec3f(cos(p) * sin(l), cos(p) * cos(l), -sin(p));
}

fn turnAround(n: vec3f, axis: vec3f, angle: f32) -> vec3f {
  return n * cos(angle) + cross(axis, n) * sin(angle) + axis * dot(axis, n) * (1.0 - cos(angle));
}

/// Where the air at `n` was before the storm wound it up. Turns are to the left in the north.
fn unwind(n: vec3f, storm: Storm, drift: f32) -> vec3f {
  let centre = fromDegrees(storm.place + vec2f(drift, 0.0));
  let r = SPHERE_KM * acos(clamp(dot(n, centre), -1.0, 1.0)) / storm.radius;
  if (r > 5.0) { return n; }
  let angle = -sign(storm.place.y) * storm.turns * 2.0 * PI * exp(-r * r * 0.75) * (1.0 + 0.4 * exp(-r * 4.0));
  return turnAround(n, centre, angle);
}

fn latitudeOf(n: vec3f) -> f32 { return degrees(asin(clamp(-n.z, -1.0, 1.0))); }

/// Heights of the tops of the single clouds of fair weather, in kilometres.
fn heapTops(q: vec2f) -> f32 {
  var top = 0.0;
  var spacings = HEAP_SPACING;
  for (var population = 0; population < 3; population++) {
    let home = vec2i(floor(q / spacings[population]));
    for (var i = 0; i < 9; i++) {
      let heap = heapIn(home + vec2i(i % 3, i / 3) - 1, population, q, 1.75);
      if (heap.radius == 0.0) { continue; }
      let d = length(q - heap.centre) / (1.75 * heap.radius);
      if (d < 1.0) { top = max(top, 0.62 + (0.45 * heap.radius + heap.tower) * (0.75 * pow(1.0 - d * d, 0.42) + 0.25 * pow(1.0 - d, 2.0))); }
    }
  }
  return top;
}

/// Where the boat of the first scene lies, 150 km from the anchor (bearing 205).
const BOAT = vec2f(-63.4, -135.9);

/// What those on the boat see, in place of the clouds of chance: x is how much of these is left, for a clean horizon,
/// and y the ice in some thin bars that lie across the glow of the dawn.
fn boatSky(q: vec2f, p: vec3f, footprint: f32) -> vec2f {
  let o = q - BOAT;
  let away = length(o);
  let left = smoothstep(100.0, 150.0, away + 40.0 * fractal(p + 1300.0, 34.0, footprint, 6));
  let bearing = degrees(atan2(o.x, o.y));
  let bars = smoothstep(0.02, 0.32, fractal(vec3f(away / 24.0, bearing / 21.0, 4.7), 1.0, 0.04, 5));
  return vec2f(left, bars * smoothstep(95.0, 125.0, away) * smoothstep(250.0, 200.0, away) * smoothstep(18.0, 45.0, bearing) * smoothstep(125.0, 105.0, bearing));
}

/// Complexes of thunderstorms: how much of a shield of ice there is above, how near its middle, and how it streams
/// outwards in rays.
fn complexes(p: vec3f, size: f32, activity: f32, ragged: f32, footprint: f32) -> vec3f {
  let at = p / size;
  let cell = vec3i(floor(at));
  var shield = 0.0;
  var middle = 0.0;
  var rays = 0.0;
  for (var i = 0; i < 27; i++) {
    let o = cell + vec3i(i % 3, (i / 3) % 3, i / 9) - 1;
    let r = cellRandom(o);
    let s = cellRandom(o + 37);
    if (s.x > activity) { continue; }
    let away = at - (vec3f(o) + 0.15 + 0.7 * r);
    let radius = mix(0.2, 0.62, s.y);
    let d = length(away) / radius * (1.0 + 1.5 * ragged);
    if (d > 1.7) { continue; }
    let own = smoothstep(1.0, 0.3, d);
    if (own >= shield) {
      let out = away / max(length(away), 1e-3);
      rays = fractal(out * 1.1 + vec3f(o) * 3.7 + 0.12 * d, 0.5, 0.02 + footprint / (size * radius), 5);
    }
    shield = max(shield, own);
    middle = max(middle, smoothstep(0.55, 0.0, d));
  }
  return vec3f(shield, middle, rays);
}

/// Distance to the nearest and the second nearest of points strewn at random, one per cell.
fn cells(p: vec3f) -> vec2f {
  let cell = vec3i(floor(p));
  let f = p - floor(p);
  var near = vec2f(9.0);
  for (var i = 0; i < 27; i++) {
    let o = vec3i(i % 3, (i / 3) % 3, i / 9) - 1;
    let d = length(vec3f(o) + 0.15 + 0.7 * cellRandom(cell + o) - f);
    if (d < near.x) { near = vec2f(d, near.x); } else { near.y = min(near.y, d); }
  }
  return near;
}

fn bump(centre: f32, width: f32, x: f32) -> f32 { return exp(-sq((x - centre) / width)); }

/// A texel of the map: where it is, where its air came from, and patterns that much of the weather shares.
struct Place {
  // On the plane of the maps, on a sphere of radius 1, and in degrees.
  q: vec2f,
  n: vec3f,
  place: vec2f,
  // For patterns in space, which drift with the wind.
  p: vec3f,
  footprint: f32,
  time: f32,
  // Before the storms wound it up.
  carriedFrom: vec3f,
  // Share of the weather of middle latitudes.
  middle: f32,
  eddies: vec3f,
  torn: vec3f,
  // Noise that was carried along, so that it is drawn out into streaks.
  carried: f32,
  strands: f32,
  billow: f32,
  broad: f32,
}

/// As in the map.
struct Sky { low: f32, deep: f32, cirrus: f32, sheet: f32 }

/// `still` is how far around the anchor nothing drifts, in kilometres.
fn placeOf(q: vec2f, footprint: f32, time: f32, still: f32) -> Place {
  let n = sphereFromPlane(q);
  // Patterns drift with the wind and change as they do, but not where single clouds are known.
  let drift = vec3f(0.0, time * 260.0 * smoothstep(still, 2.7 * still + 1.0, length(q)), 0.0);
  let p = n * SPHERE_KM + drift;
  // The way back along the wind.
  var source = n;
  for (var i = 0; i < STORM_COUNT; i++) { source = unwind(source, STORMS[i], (time - 4.0) * 7.0); }
  let eddies = fractalVector(p, 1500.0, footprint, 6);
  source = normalize(source + eddies * 0.13);
  source = unwind(source, CYCLONE, (4.0 - time) * 2.5);
  let carriedFrom = source * SPHERE_KM + drift;
  var at: Place;
  at.q = q;
  at.n = n;
  at.place = vec2f(degrees(atan2(n.x, n.y)) + ANCHOR_LONGITUDE, latitudeOf(n));
  at.p = p;
  at.footprint = footprint;
  at.time = time;
  at.carriedFrom = carriedFrom;
  at.middle = smoothstep(24.0, 36.0, abs(at.place.y));
  at.eddies = eddies;
  at.torn = fractalVector(p + 8100.0, 150.0, footprint, 7) * 60.0;
  at.carried = fractal(carriedFrom + 900.0, 850.0, footprint, 10);
  at.strands = fractal(carriedFrom * vec3f(0.35, 0.35, 1.0) + 300.0, 240.0, footprint, 8);
  at.billow = fractal(p - 1500.0, 160.0, footprint, 9);
  at.broad = fractal(p + 2500.0, 1400.0, footprint, 5);
  return at;
}

/// Middle latitudes: torn sheets of low cloud and ice between the storms.
fn addWesterlies(sky: ptr<function, Sky>, at: Place) {
  let south = f32(at.place.y < 0.0);
  let mottled = 0.3 + 1.1 * smoothstep(-0.25, 0.4, fractal(at.carriedFrom - 700.0, 70.0, at.footprint, 6) + 0.6 * at.billow);
  (*sky).low = at.middle * mix(0.12, 0.36, south) * smoothstep(-0.05, 0.5, at.strands + 0.7 * at.carried + 0.6 * at.billow) * mottled;
  (*sky).sheet = 0.6 * at.middle;
  (*sky).cirrus = 0.4 * at.middle * smoothstep(0.1, 0.7, at.strands + 0.7 * at.carried + 0.3 * at.billow);
}

/// A cyclone of middle latitudes is a comma: a shield of cloud some hundred kilometres wide that wraps around the
/// centre and trails off as a cold front, with dry air on its inner side, and cells in the cold air behind.
fn addComma(sky: ptr<function, Sky>, at: Place, storm: Storm) {
  let centre = fromDegrees(storm.place + vec2f((at.time - 4.0) * 7.0, 0.0));
  if (dot(at.n, centre) < cos(2.3 * storm.radius / SPHERE_KM)) { return; }
  let east = normalize(cross(vec3f(0.0, 0.0, -1.0), centre));
  let bent = at.eddies * 480.0 + at.torn * 1.6;
  let p = at.n * SPHERE_KM + bent;
  // Towards the east and the pole, so that both hemispheres are the same.
  let o = vec2f(dot(p, east), dot(p, cross(centre, east)) * sign(storm.place.y)) / storm.radius;
  let r = max(length(o), 0.02);
  // From a tip west of the centre over the pole and the east side to the tail, the line along which the clouds end.
  let turn = atan2(o.y, o.x) - 2.9 + 1.9 * log(r / 0.22);
  let away = r * storm.radius * 0.466 * (turn - 2.0 * PI * round(turn / (2.0 * PI)));
  let tail = smoothstep(0.6, 1.15, r);

  // Fibres along the flow, finer ones of ice across it.
  let fibres = fractal(vec3f(away / 330.0, 2.2 * log(r), storm.place.x), 1.0, at.footprint / 330.0, 8);
  let ends = smoothstep(0.1, 0.42, r + 0.12 * fibres) * smoothstep(1.95, 1.2, r);
  let rough = fractal(p + 1700.0, 190.0, at.footprint, 8);
  let large = fractal(p - 2600.0, 620.0, at.footprint, 6);
  let width = storm.radius * (0.17 + 0.5 * exp(-sq((r - 0.52) / 0.36))) * (1.0 + 0.5 * fibres + 1.1 * rough + 1.1 * large);
  let inner = smoothstep(-0.015, 0.035, away / storm.radius + 0.03 * rough);
  let shield = ends * inner * smoothstep(1.35, 0.0, away / max(width, 30.0));
  let pattern = saturate(0.68 + 0.6 * fibres + 1.2 * rough + 0.7 * large);
  // The tail breaks into cells.
  let cell = cells(p / 105.0);
  let broken = mix(1.0, smoothstep(0.62, 0.3, cell.x + 0.5 * rough), 0.8 * tail);
  let core = exp(-sq(away / (0.55 * max(width, 30.0)) - 0.5)) * mix(1.0, 0.6, tail);
  (*sky).deep = max((*sky).deep, shield * broken * pattern * mix(0.36, 0.86, core));
  let under = shield * broken * smoothstep(0.15, 0.6, pattern);
  (*sky).low = max((*sky).low, 0.85 * under);
  (*sky).sheet = max((*sky).sheet, under);
  (*sky).cirrus = max((*sky).cirrus, ends * 0.8 * smoothstep(-0.02, 0.06, away / storm.radius) * smoothstep(1.9, 0.5, away / max(width, 30.0) - 0.5 * fibres - 0.6 * rough) * (0.55 + 0.6 * fibres + 0.4 * rough));

  // Behind the front.
  let behind = ends * smoothstep(-0.03, -0.12, away / storm.radius) * smoothstep(-0.95, -0.35, away / storm.radius) * smoothstep(0.3, 0.6, r);
  let open = cells(p / 74.0);
  let rings = smoothstep(0.42, 0.1, open.y - open.x) * smoothstep(-0.45, 0.2, rough + 0.5 * at.billow);
  let clear = smoothstep(0.02, -0.03, away / storm.radius) * ends * smoothstep(-0.24, -0.08, away / storm.radius + 0.1 * rough);
  (*sky).low = mix((*sky).low * (1.0 - 0.9 * clear), 0.55 * rings, 0.85 * behind);
  (*sky).sheet *= 1.0 - behind;
}

/// How much of what storms live on there is, in the tropics.
fn stormSupply(at: Place) -> f32 {
  let africa = area(at.place, vec2f(22.0, -6.0), vec2f(15.0, 13.0));
  let islands = area(at.place, vec2f(122.0, -3.0), vec2f(30.0, 10.0));
  let line = -7.5 + 5.0 * islands + 3.0 * at.broad;
  let rising = 0.95 * bump(line, 4.6, at.place.y) + 0.35 * bump(4.5, 2.6, at.place.y) * smoothstep(0.0, 0.3, at.broad + 0.1);
  // Also over the Bay of Bengal, in sight of those who spend the night above India.
  let bay = max(area(at.place, vec2f(88.0, 11.5), vec2f(5.5, 4.0)), 0.8 * area(at.place, vec2f(65.0, 10.0), vec2f(3.5, 2.5)));
  return max(max(rising, 1.05 * bay), max(0.85 * africa, 0.9 * islands));
}

/// Air rises along a wavy line near the equator, in clusters of thunderstorms that trail cirrus.
fn addStorms(sky: ptr<function, Sky>, at: Place, supply: f32) {
  let clusters = fractal(at.p + 5200.0, 620.0, at.footprint, 4) + 0.4 * fractal(at.p + 7000.0, 210.0, at.footprint, 5);
  let gather = smoothstep(0.05, 0.42, clusters + 0.55 * (supply - 0.62));
  let ragged = fractal(at.p + at.torn * 0.5 + 6100.0, 58.0, at.footprint, 8);
  let clear = smoothstep(230.0, 480.0, length(at.q) + 90.0 * at.billow);
  let activity = saturate(gather * supply * 1.15) * clear;
  var great = vec3f(0.0);
  var lesser = vec3f(0.0);
  if (activity > 0.0) {
    great = complexes(at.p + at.torn * 1.6, 560.0, activity, ragged, at.footprint);
    lesser = complexes(at.p + at.torn + 777.0, 210.0, activity * 0.85, ragged, at.footprint);
  }
  let shield = max(great.x, lesser.x);
  let core = max(great.y, lesser.y);
  let rays = select(lesser.z, great.z, great.x > lesser.x);
  // Flat tops fray into rays of ice, and the strongest updraughts shoot through them.
  let shoots = smoothstep(0.12, 0.42, fractal(at.p + 2300.0, 26.0, at.footprint, 5) + 0.25 * core);
  let folds = 1.0 - 2.4 * abs(fractal(at.p + at.torn * 0.3 + 2300.0, 30.0, at.footprint, 7));
  (*sky).deep = max((*sky).deep, smoothstep(0.1, 0.9, shield + 0.45 * rays + 0.45 * ragged) * clamp(0.3 + 0.34 * shield + 0.1 * folds + 0.24 * shoots * core, 0.2, 0.98));
  (*sky).cirrus = max((*sky).cirrus, smoothstep(0.0, 0.6, shield + 0.9 * rays * smoothstep(0.0, 0.4, shield) + 0.25 * at.strands) * 0.82);
  // Veils of old anvils drift towards the west.
  let plume = fractal(at.p * vec3f(0.45, 1.0, 1.0) + vec3f(120.0, 0.0, 0.0) + 5200.0, 620.0, at.footprint, 7);
  (*sky).cirrus = max((*sky).cirrus, supply * clear * smoothstep(0.0, 0.7, clusters * 0.6 + plume * 0.6 + 0.35 * (supply - 0.6) + 0.5 * at.strands + 0.1) * 0.78);
}

/// Trade winds: small heaps in streets and patches with bare lanes, and decks where the sea is cold.
fn addTrades(sky: ptr<function, Sky>, at: Place, supply: f32) {
  let patches = fractal(at.p + 3300.0, 210.0, at.footprint, 8);
  let arid = max(max(area(at.place, vec2f(18.0, 24.0), vec2f(26.0, 9.0)), area(at.place, vec2f(50.0, 25.0), vec2f(14.0, 11.0))),
    max(area(at.place, vec2f(76.0, 23.0), vec2f(12.0, 9.0)), 0.9 * area(at.place, vec2f(130.0, -25.0), vec2f(16.0, 7.0))));
  // Too small to show one by one, but in the same clusters, arcs and streets as those near the anchor.
  let moisture = moistureAt(at.p, at.footprint);
  let fair = (1.0 - at.middle) * (1.0 - 0.95 * arid) * saturate(0.8 + 0.5 * at.broad + 0.3 * supply);
  (*sky).low = max((*sky).low * (1.0 - 0.85 * arid), fair * 0.72 * pow(moisture, 1.9));
  (*sky).deep = max((*sky).deep, fair * 0.3 * smoothstep(0.6, 0.85, moisture + 0.3 * fractal(at.p + 40.0, 15.0, at.footprint, 4)) * smoothstep(8.0, 2.0, at.footprint));

  // Decks of stratocumulus over cold water, and over the south of China.
  let deck = area(at.place, vec2f(4.0, -16.0), vec2f(11.0, 10.0)) + area(at.place, vec2f(101.0, -27.0), vec2f(12.0, 7.0)) +
    0.95 * area(at.place, vec2f(110.0, 26.5), vec2f(9.0, 4.5)) + 0.7 * area(at.place, vec2f(62.0, -32.0), vec2f(12.0, 5.0));
  let decked = smoothstep(0.35, 0.95, deck + 0.8 * at.carried + 0.7 * patches);
  if (decked > 0.0) {
    let closed = cells(at.p / 34.0 + at.eddies * 1.5);
    let tiled = smoothstep(0.02, 0.24, closed.y - closed.x);
    (*sky).low = mix((*sky).low, mix(0.12, 0.8, tiled) * smoothstep(-0.45, 0.3, patches + 0.6 * at.carried), decked);
  }
  (*sky).sheet = max((*sky).sheet, decked);
  // Cold air from the continent over the warm sea east of Asia, in streets.
  let outbreak = area(at.place, vec2f(136.0, 33.0), vec2f(12.0, 7.0));
  if (outbreak > 0.004) { (*sky).low = max((*sky).low, outbreak * smoothstep(-0.3, 0.25, fractal(vec3f(at.p.x * 0.3 + at.p.z * 0.25, at.p.y * 0.3, at.p.z * 1.2 - at.p.x * 0.5) + 60.0, 34.0, at.footprint, 5) + 0.2)); }
}

/// Jet streams draw cirrus out over the deserts.
fn addJets(sky: ptr<function, Sky>, at: Place) {
  let jet = bump(27.0 + 5.0 * at.broad, 5.0, at.place.y) + 0.5 * bump(-31.0 + 6.0 * at.broad, 4.0, at.place.y);
  let threads = fractal(vec3f(at.p.x * 0.22 + at.p.z * 0.08, at.p.y * 0.22, at.p.z) + at.eddies * 90.0, 130.0, at.footprint, 8);
  (*sky).cirrus = max((*sky).cirrus, jet * smoothstep(0.0, 0.5, threads + 0.6 * at.broad + 0.1) * 0.55);
}

/// The tropical cyclone: an eye, its wall, arms of rain, and a veil that spreads out above.
fn addCyclone(sky: ptr<function, Sky>, at: Place) {
  let eye = CYCLONE.place + vec2f((4.0 - at.time) * 2.5, 0.0);
  let centre = fromDegrees(eye);
  let r = SPHERE_KM * acos(clamp(dot(at.n, centre), -1.0, 1.0));
  if (r > 1400.0) { return; }
  let axis = normalize(cross(vec3f(0.0, 0.0, -1.0), centre));
  let angle = atan2(dot(at.n, axis), dot(at.n, cross(centre, axis)));
  let winding = angle + 2.6 * log(max(r, 12.0) / 100.0);
  let shreds = fractal(at.carriedFrom * 1.6 + 40.0, 260.0, at.footprint, 8);
  let arms = 0.5 + 0.5 * cos(winding * 2.0 + 2.4 * shreds) + 0.25 * cos(winding * 5.0 + 3.0 * shreds);
  let shield = smoothstep(330.0, 130.0, r * (1.0 + 0.55 * shreds) - 90.0 * arms);
  let bands = smoothstep(0.62, 1.05, arms + 0.6 * shreds) * smoothstep(860.0, 240.0, r);
  let hole = smoothstep(13.0, 30.0, r);
  let whole = max(shield, bands) * hole;
  let within = smoothstep(1100.0, 500.0, r);
  (*sky).deep = mix((*sky).deep, whole * mix(0.72, 0.97, shield), within);
  (*sky).cirrus = mix((*sky).cirrus, max(smoothstep(720.0, 160.0, r * (1.0 + 0.8 * shreds)) * (0.35 + 0.5 * smoothstep(-0.2, 0.3, at.strands)), (*sky).cirrus * 0.3) * hole, within);
  (*sky).low = mix((*sky).low, max(0.55 * smoothstep(-0.3, 0.3, shreds + 0.3 * arms - 0.1), whole) * mix(0.35, 1.0, hole), within);
}

/// A weak low of the tropics: no eye, but clusters and heaps in bands that curve into it.
fn addLow(sky: ptr<function, Sky>, at: Place, low: Storm) {
  let centre = fromDegrees(low.place + vec2f((4.0 - at.time) * 2.0, 0.0));
  let s = SPHERE_KM * acos(clamp(dot(at.n, centre), -1.0, 1.0)) / low.radius;
  if (s > 1.7) { return; }
  let axis = normalize(cross(vec3f(0.0, 0.0, -1.0), centre));
  let angle = atan2(dot(at.n, axis), dot(at.n, cross(centre, axis)));
  let shreds = fractal(at.p + 40.0, 380.0, at.footprint, 8);
  let broken = fractal(at.p + at.torn - 90.0, 95.0, at.footprint, 7);
  let arms = 0.5 + 0.5 * cos(2.0 * (sign(-low.place.y) * angle + low.turns * log(max(s, 0.06))) + 5.5 * shreds + 1.2 * broken);
  let within = smoothstep(1.7, 0.7, s + 0.8 * shreds);
  let band = within * smoothstep(0.4, 1.1, arms + 0.7 * shreds + 0.8 * broken);
  // Dry air between the bands.
  (*sky).deep = mix((*sky).deep, band * smoothstep(0.0, 0.45, broken) * (0.42 + 0.9 * max(broken, 0.0)), 0.9 * within);
  (*sky).low = mix((*sky).low, band * 0.5 * smoothstep(-0.35, 0.2, broken), 0.9 * within);
  (*sky).cirrus = mix((*sky).cirrus, 0.6 * smoothstep(0.3, 1.2, arms + 0.8 * shreds + 1.1 * broken), 0.7 * within);
}

/// Single clouds, as far as the finest map reaches.
fn placeClouds(sky: ptr<function, Sky>, at: Place, fibres: f32) {
  let wobble = fractalVector(at.p + 500.0, 5.0, at.footprint, 5).xy * 2.0 + fractalVector(at.p + 900.0, 1.9, at.footprint * 0.6, 3).xy * 1.5;
  // With creases between their turrets, down to the sea where they are low, however closely they stand.
  let creases = abs(fractal(at.p + 2100.0, 5.2, at.footprint * 0.7, 4)) + 0.6 * abs(fractal(at.p + 3700.0, 2.3, at.footprint * 0.6, 3));
  let sunk = 2.3 * smoothstep(0.2, 0.0, creases) + 1.5 * max(-fractal(at.p + 1500.0, 13.0, at.footprint, 4), 0.0);
  let boat = boatSky(at.q, at.p, at.footprint);
  // Scaled down, clouds would turn into shreds.
  (*sky).deep = max(heapTops(at.q + wobble) - sunk, 0.0) * smoothstep(0.45, 0.55, boat.x) / HIGHEST_CLOUD;
  (*sky).low = 0.6 * pow(moistureAt(at.p, at.footprint), 1.9) * boat.x;
  (*sky).sheet = 0.0;
  (*sky).cirrus = max((*sky).cirrus * mix(0.25, 1.0, smoothstep(40.0, 135.0, length(at.q - BOAT))), 0.55 * boat.y);
  // Huvadhu lies open below the climber.
  (*sky).cirrus *= smoothstep(38.0, 85.0, length(at.q - vec2f(-24.0, 60.0)) + 60.0 * fibres);
  // Ice that streams away from the highest tower of cumulus_bake.wgsl.
  let fray = vec2f(fractal(at.p + 11.0, 16.0, at.footprint, 7), fractal(at.p + 47.0, 16.0, at.footprint, 7)) * 15.0;
  let o = (at.q - vec2f(36.0, 3.4) + fray) / vec2f(17.0, 7.5);
  (*sky).cirrus = max((*sky).cirrus, smoothstep(1.3, 0.0, length(o)) * (0.62 + 0.9 * fibres + 0.7 * fractal(at.p + 90.0, 7.0, at.footprint, 5)));
}

@compute @workgroup_size(8, 8)
fn weatherMain(@builtin(global_invocation_id) id: vec3u) {
  let uv = (vec2f(id.xy + weather.origin) + 0.5) / weather.size * 2.0 - 1.0;
  if (weather.layer == WEATHER_LAYERS_COUNT) {
    let whole = placeOf(vec2f(uv.x, -uv.y) * PLANET_KM, PLANET_KM * 2.0 / weather.size, weather.days, 0.0);
    textureStore(weatherOut, id.xy + weather.origin, saturate(planetWeather(whole)));
    return;
  }
  let layer = WEATHER_LAYERS[weather.layer];
  let at = placeOf(layer.xy + vec2f(uv.x, -uv.y) * layer.z, layer.z * 2.0 / weather.size, weather.days, 330.0);
  var clouds = Sky(0.0, 0.0, 0.0, 0.0);
  if (at.middle > 0.0) { addWesterlies(&clouds, at); }
  var storms = STORMS;
  if (abs(at.place.y) > 15.0) {
    for (var i = 0; i < STORM_COUNT; i++) { addComma(&clouds, at, storms[i]); }
  }
  let supply = stormSupply(at);
  addStorms(&clouds, at, supply);
  addTrades(&clouds, at, supply);
  addJets(&clouds, at);
  addCyclone(&clouds, at);
  var lows = LOWS;
  for (var i = 0; i < 2; i++) { addLow(&clouds, at, lows[i]); }

  // Ice in fibres that the wind bends, with gaps between, hooks at their ends, and never twice the same strength.
  let bends = fractalVector(at.p + 1230.0, 420.0, at.footprint, 4) * 170.0 + at.torn * 0.25;
  let flow = at.p + bends;
  let fibres = fractal(vec3f((flow.x * 0.94 - flow.z * 0.34) * 0.13, flow.y * 0.13, flow.z * 0.94 + flow.x * 0.34) + 70.0, 26.0, at.footprint, 9);
  let sheets = smoothstep(-0.12, 0.42, fractal(at.p + 990.0, 240.0, at.footprint, 5) + 0.35 * fractal(at.p - 610.0, 70.0, at.footprint, 5));
  clouds.cirrus = max(clouds.cirrus, (1.0 - at.middle) * (0.12 + 0.45 * sheets) * sheets * smoothstep(-0.12, 0.5, fibres + 0.3 * sheets));

  if (at.footprint < 1.0) { placeClouds(&clouds, at, fibres); }
  textureStore(weatherOut, id.xy + weather.origin, saturate(vec4f(clouds.low, clouds.deep, clouds.cirrus, clouds.sheet)));
}

/// The map of the last layer, as it is while its clearance is found.
var clearMap: texture_2d<f32>;
/// Its texels across a cell of that.
const CLEAR_TEXELS = 4;

/// Marks the cells of the last layer that have clouds of some kind, or would mix with those: more than `least` in r or g.
fn markWeather(id: vec3u, least: vec2f) {
  var found = NOTHING;
  for (var y = -1; y <= CLEAR_TEXELS; y++) {
    for (var x = -1; x <= CLEAR_TEXELS; x++) {
      let at = clamp(vec2i(id.xy) * CLEAR_TEXELS + vec2i(x, y), vec2i(0), vec2i(textureDimensions(clearMap)) - 1);
      if (any(textureLoad(clearMap, at, 0).rg >= least)) { found = 0.0; }
    }
  }
  textureStore(clearOut, id, vec4f(found));
}

/// As in clouds.wgsl.
@compute @workgroup_size(8, 8)
fn markClouds(@builtin(global_invocation_id) id: vec3u) { markWeather(id, vec2f(0.02, 0.037)); }

/// Those that may be higher than CLEAR_ABOVE.
@compute @workgroup_size(8, 8)
fn markTowers(@builtin(global_invocation_id) id: vec3u) { markWeather(id, vec2f(2.0, (CLEAR_ABOVE - 0.8) / (1.3 * HIGHEST_CLOUD))); }

/// The same as `clearFrom`, for towers.
var clearHigh: texture_3d<f32>;

/// Puts the distances to the nearest cloud and tower in the place of what that layer has no use for, as all its clouds
/// are heaps: four bits each, see `clearAt` in weather.wgsl.
@compute @workgroup_size(8, 8)
fn weatherClear(@builtin(global_invocation_id) id: vec3u) {
  let texel = 2.0 * WEATHER_LAYERS[WEATHER_LAYERS_COUNT - 1].z / f32(textureDimensions(clearMap).x);
  let cell = vec3u(id.xy / u32(CLEAR_TEXELS), 0u);
  let squared = vec2f(textureLoad(clearFrom, cell, 0).r, textureLoad(clearHigh, cell, 0).r);
  let clear = vec2f(clearCells(squared.x, 1.42), clearCells(squared.y, 1.42)) * f32(CLEAR_TEXELS) * texel;
  let steps = floor(clamp(2.0 * log2(max(clear, vec2f(1e-3))), vec2f(0.0), vec2f(15.0)));
  textureStore(weatherOut, id.xy, vec4f(textureLoad(clearMap, id.xy, 0).rgb, (steps.x * 16.0 + steps.y) / 255.0));
}
