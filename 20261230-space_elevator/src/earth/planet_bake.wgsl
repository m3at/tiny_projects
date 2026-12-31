// The weather as satellites see the whole disc in March, for the view from thousands of kilometres. Unlike the maps of
// weather_bake.wgsl, it is a picture: in r how much light low clouds reflect, in g the same for deep ones, in b how much
// thin ice hides, and in a the height of the tops (1 is 17 km), which the sun models.

/// Fronts of middle latitudes, one after the other as they come from the west: twice as many as in the finer maps.
const FRONTS = array(
  Storm(vec2f(-36.0, -51.0), 1900.0, 0.3), Storm(vec2f(18.0, -48.0), 1700.0, 0.34), Storm(vec2f(54.0, -44.0), 1400.0, 0.3),
  Storm(vec2f(86.0, -50.0), 2000.0, 0.38), Storm(vec2f(116.0, -43.0), 1300.0, 0.34), Storm(vec2f(143.0, -51.0), 1800.0, 0.34),
  Storm(vec2f(-8.0, 54.0), 1500.0, 0.3), Storm(vec2f(33.0, 51.0), 1400.0, 0.3), Storm(vec2f(88.0, 57.0), 1300.0, 0.3),
  Storm(vec2f(150.0, 43.0), 1600.0, 0.3));
const FRONT_COUNT = 10;

struct Picture { low: f32, deep: f32, ice: f32, top: f32 }

fn cover(picture: ptr<function, Picture>, deep: f32, ice: f32, top: f32) {
  (*picture).top = max((*picture).top, top);
  (*picture).deep = max((*picture).deep, deep);
  (*picture).ice = 1.0 - (1.0 - (*picture).ice) * (1.0 - ice);
}

/// The belt of thunderstorms near the equator, from Africa to New Guinea: clusters with bright cores under shields of
/// ice, scattered cells around them, and the milky veils that they leave.
fn addBelt(picture: ptr<function, Picture>, at: Place) {
  let land = max(area(at.place, vec2f(22.0, -8.0), vec2f(15.0, 10.0)), area(at.place, vec2f(118.0, -3.0), vec2f(30.0, 9.5)));
  let meander = fractal(vec3f(at.place.x / 24.0, 3.3 + 0.35 * at.time, 0.0), 1.0, 0.05, 3);
  let line = -6.0 + 9.0 * meander;
  let sea = 0.95 * bump(line, 4.6, at.place.y) + 0.45 * bump(4.5 + 6.0 * meander, 1.8, at.place.y) * smoothstep(-0.1, 0.3, at.broad);
  let dry = max(area(at.place, vec2f(45.0, 5.0), vec2f(7.0, 9.0)), area(at.place, vec2f(76.0, 16.0), vec2f(13.0, 9.0)));
  let supply = max(sea, land) * (1.0 - 0.9 * dry);
  if (supply < 0.02) { return; }
  let p = at.p + at.torn * 1.5;
  let great = fractal(p + 5200.0, 1500.0, at.footprint, 9);
  let ragged = fractal(p + 6100.0, 150.0, at.footprint, 7);
  let folds = 1.0 - 2.6 * abs(fractal(at.p + at.torn * 0.8 + 2300.0, 170.0, at.footprint, 6));
  let shield = complexes(p, 780.0, saturate(1.1 * supply), 0.8 * ragged, at.footprint);
  let gather = supply - 0.88 + 1.5 * great + 0.62 * shield.x + 0.3 * ragged;
  // Upper winds draw the ice out towards the west.
  let drawn = fractal(at.p * vec3f(0.35, 0.35, 1.0) + at.torn * 1.5 + 1200.0, 480.0, at.footprint, 8);
  let anvil = smoothstep(-0.02, 0.55, gather + 0.15 * shield.z);
  let core = smoothstep(0.28, 0.72, gather + 0.75 * ragged + 0.12 * folds + 0.25 * shield.y);
  let veil = smoothstep(-0.4, 0.55, gather + 1.1 * drawn + 0.3 * at.strands);
  cover(picture, (0.44 + 0.12 * folds) * anvil * sqrt(anvil) + 0.46 * core * anvil, 0.55 * veil * smoothstep(0.05, 0.4, supply), anvil * (0.55 + 0.3 * core + 0.4 * ragged + 0.12 * folds));
  // Single storms, small and bright, in lines and swarms.
  let swarm = fractal(at.p + 3100.0, 520.0, at.footprint, 4);
  let cell = fractal(at.p + at.torn * 0.6 + 910.0, 120.0, at.footprint, 6);
  let count = cell + 0.9 * swarm + 0.5 * supply - 0.5;
  let single = smoothstep(0.1, 0.4, count);
  cover(picture, 0.74 * single, 0.25 * smoothstep(-0.15, 0.3, count), 0.5 * single);
}

/// Stratocumulus over cold water: closed cells like paving, and rifts of open ones like lace.
fn addDecks(picture: ptr<function, Picture>, at: Place) {
  let own = area(at.place, vec2f(3.0, -18.0), vec2f(13.0, 12.0)) + 1.1 * area(at.place, vec2f(99.0, -27.0), vec2f(14.0, 9.0)) +
    0.75 * area(at.place, vec2f(66.0, -32.0), vec2f(15.0, 6.0)) + 0.8 * area(at.place, vec2f(112.0, 26.0), vec2f(8.0, 4.0)) +
    0.6 * area(at.place, vec2f(41.0, -33.0), vec2f(9.0, 6.0));
  if (own < 0.03) { return; }
  let bends = at.p + at.torn * 1.2;
  let sheet = fractal(bends + 330.0, 900.0, at.footprint, 9);
  let deck = smoothstep(0.22, 0.62, own + 0.95 * sheet);
  let rift = smoothstep(0.06, 0.2, fractal(bends - 810.0, 620.0, at.footprint, 6));
  // Of many sizes, and in places drawn out along the wind.
  let scale = exp2(1.1 * fractal(at.p + 1400.0, 1100.0, at.footprint, 3));
  let bent = at.p + at.torn * 1.1 + 40.0 * at.eddies;
  let closed = cells(bent / (66.0 * scale));
  let open = cells(bent / (96.0 * scale));
  let rolls = fractal(bent * vec3f(0.5, 0.5, 1.2) - 90.0, 95.0, at.footprint, 5);
  let paving = 0.36 + 0.14 * smoothstep(0.0, 0.5, closed.y - closed.x) + 0.42 * rolls + 0.38 * sheet;
  let lace = 0.42 * smoothstep(0.2, 0.03, open.y - open.x);
  (*picture).low = max((*picture).low, deck * mix(paving, lace, rift));
  (*picture).top = max((*picture).top, 0.09 * deck);
}

/// Arcs around open cells of many sizes. Few of them close, or they would look like the hide of a giraffe.
fn arcsAt(at: Place) -> f32 {
  let scale = exp2(1.5 * fractal(at.p + 2900.0, 700.0, at.footprint, 4));
  let cell = cells((at.p + at.torn * 1.7) / (88.0 * scale));
  let broken = smoothstep(-0.2, 0.3, fractal(at.p + 640.0, 140.0, at.footprint, 5));
  return broken * smoothstep(0.42, 0.0, cell.y - cell.x);
}

/// Trade cumulus is too fine to be seen: a tone, in streets along the wind and in the arcs of open cells, with clear sea
/// between. In March it belongs to the south and the Pacific, while the seas around India lie nearly bare. Its limits
/// wander by hundreds of kilometres and know nothing of coasts.
fn addTone(picture: ptr<function, Picture>, at: Place) {
  let wander = at.place + 13.0 * vec2f(fractal(at.p + 210.0, 2300.0, at.footprint, 6), fractal(at.p - 4210.0, 2300.0, at.footprint, 6));
  let south = smoothstep(1.0, -11.0, wander.y) * (1.0 - 0.9 * area(wander, vec2f(131.0, -25.0), vec2f(15.0, 7.0)));
  let pacific = 0.8 * smoothstep(112.0, 128.0, wander.x) * smoothstep(27.0, 17.0, wander.y);
  let moist = max(max(south, pacific), 0.1) * (1.0 - 0.6 * at.middle);
  // Fields some hundred kilometres wide, and what fills them.
  let field = smoothstep(-0.06, 0.34, fractal(at.p + at.torn * 1.5 + 1210.0, 1250.0, at.footprint, 7));
  let flow = at.p + at.eddies * 500.0;
  let streets = 1.0 - 3.2 * abs(fractal(vec3f(flow.x * 0.28, flow.y * 0.28, flow.z * 1.1 - flow.x * 0.35) + at.torn * 0.25, 150.0, at.footprint, 4));
  let order = mix(smoothstep(0.1, 0.9, streets), arcsAt(at), smoothstep(-0.1, 0.1, fractal(at.p - 3300.0, 1500.0, at.footprint, 4)));
  let grain = fractal(at.p + 77.0, 60.0, at.footprint, 4);
  let tone = field * (0.18 + 0.95 * order) * saturate(0.85 + 1.3 * grain);
  (*picture).low = max((*picture).low, 0.38 * moist * tone);
}

/// Middle latitudes, where little is clear: layers that overlap between the fronts, drawn out along the wind.
fn addSheets(picture: ptr<function, Picture>, at: Place) {
  let south = f32(at.place.y < 0.0);
  let flow = at.carriedFrom + at.torn * 0.8;
  let bands = fractal(vec3f(flow.x * 0.5, flow.y * 0.5, flow.z * 1.15 + 0.4 * flow.x) + 40.0, 900.0, at.footprint, 10);
  let mottled = fractal(at.p + at.torn * 0.5 - 700.0, 120.0, at.footprint, 6);
  let share = mix(-0.12, 0.2, south) + bands + 0.35 * mottled;
  let layer = smoothstep(0.02, 0.46, share) * at.middle;
  // Cells of cold air where the layers are thin.
  let lace = 0.4 * arcsAt(at) * smoothstep(0.3, -0.1, share) * smoothstep(-0.45, -0.15, share) * at.middle * south;
  (*picture).low = max((*picture).low, max(lace, layer * (0.4 + 0.65 * mottled)));
  let high = smoothstep(0.2, 0.62, share + 0.5 * at.carried) * at.middle;
  cover(picture, 0.72 * high, 0.32 * smoothstep(0.0, 0.55, bands + 0.6 * at.strands) * at.middle, 0.45 * high + 0.08 * layer);
}

/// Streaks of ice along the jet stream over Arabia, Iran and the Himalaya, and a paler one south of the tropics.
fn addStreaks(picture: ptr<function, Picture>, at: Place) {
  let axis = 28.0 + 4.0 * sin(radians(at.place.x * 3.2 + 25.0 * at.time)) + 3.0 * at.broad;
  let jet = bump(axis, 4.2, at.place.y) + 0.55 * bump(-29.0 + 6.0 * at.broad, 4.0, at.place.y);
  if (jet < 0.02) { return; }
  let tilt = at.place.y - axis;
  // Along and across the wind.
  let along = vec3f(at.place.x * 105.0 * 0.12, (tilt + 0.08 * at.place.x) * 111.0, 31.0 * at.time) + at.torn * vec3f(0.3, 0.45, 1.0);
  let threads = fractal(along, 210.0, at.footprint, 8);
  let patches = fractal(at.p + at.torn - 1900.0, 1100.0, at.footprint, 5);
  let streak = jet * smoothstep(-0.05, 0.5, threads + 0.9 * patches);
  cover(picture, 0.0, 0.6 * streak, 0.0);
}

fn planetWeather(at: Place) -> vec4f {
  var picture = Picture(0.0, 0.0, 0.0, 0.0);
  addTone(&picture, at);
  if (at.middle > 0.0) { addSheets(&picture, at); }
  addDecks(&picture, at);

  // Fronts and the cyclone are those of the finer maps.
  var sky = Sky(0.0, 0.0, 0.0, 0.0);
  if (abs(at.place.y) > 15.0) {
    var fronts = FRONTS;
    for (var i = 0; i < FRONT_COUNT; i++) { addComma(&sky, at, fronts[i]); }
  }
  addCyclone(&sky, at);
  picture.low = max(picture.low, 0.6 * sky.low);
  cover(&picture, 0.97 * smoothstep(0.03, 0.7, sky.deep), 0.55 * sky.cirrus, 0.75 * sky.deep);

  addBelt(&picture, at);
  addStreaks(&picture, at);
  // Fog fills the plain of the Ganges on winter mornings.
  let fog = area(at.place, vec2f(83.0, 26.3), vec2f(6.5, 1.3)) * smoothstep(-0.3, 0.2, at.billow + 0.4);
  picture.low = max(picture.low, 0.3 * fog);
  return vec4f(picture.low, picture.deep, picture.ice, picture.top);
}
