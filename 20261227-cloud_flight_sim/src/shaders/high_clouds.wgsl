// The clouds above the cumulus: a veil of ice, fleets of small cells below it, and smooth caps over the
// highest islands. From afar each layer is a sheet that a ray crosses once. Near its height a sheet would
// smear along the horizon, so there it is a volume that rays march through.
//
// Positions named `p` are in kilometres and drift with the wind.

const ICE_ALTITUDE = 9500.0;
// Half the depth of the slab that holds all of the ice, and the spread of the ice around its middle.
const ICE_REACH = 1500.0;
const ICE_SPREAD = 230.0;
// Vertical optical depth per unit of `iceDepth`.
const ICE_EXTINCTION = 0.45;
// Width of the lanes that its streaks lie in, and the distance from one streak to the next, in kilometres.
const STREAK_LANE = 9.0;
const STREAK_LENGTH = 55.0;

const CELL_ALTITUDE = 6200.0;
const CELL_BASE = 80.0;
const CELL_TOP = 260.0;
// Per metre, on average over the depth of a cell and in its middle.
const CELL_EXTINCTION = 0.014;
const CORE_EXTINCTION = 0.025;

fn planar(p: vec2f, slice: f32) -> vec4f {
  return textureSampleLevel(shapeTile, linearRepeat, vec3f(p, slice), 0.0);
}

/// Lays one cloud over another. Light is in rgb, dimmed by the opacity in a.
fn over(front: vec4f, back: vec4f) -> vec4f { return front + back * (1.0 - front.a); }

/// The stretch of a ray between two heights above the sea; empty when y <= x.
fn slab(dir: vec3f, low: f32, high: f32) -> vec2f {
  let floor_ = intersectShell(dir, low);
  let roof = intersectShell(dir, high);
  if (frame.altitude > high) { return vec2f(roof.x, select(roof.y, floor_.x, floor_.x > 0.0)); }
  return vec2f(select(0.0, floor_.y, frame.altitude < low), select(roof.y, floor_.x, floor_.x > 0.0));
}

/// The great storm leaves no room for others.
fn besideTempest(p: vec2f) -> f32 {
  return min(4.0 * frame.tempest.w, 1.0) * falloff(130.0, 170.0, length(p - frame.cirrusCamera - frame.tempest.xy / 1000.0));
}

/// Fibrous high ice clouds, combed out along the upper wind. Without `fine` only broad fibres remain.
fn iceDepth(p: vec2f, fine: bool) -> f32 {
  let patches = planar(p / 131.072, 0.7).g * 0.55 + planar(p / 40.0, 0.2).a * 0.45;
  // Even the densest streaks need some help from there.
  let least = 0.66 - 0.28 * frame.cirrus + besideTempest(p);
  if (patches * 0.6 + 0.47 < least) { return 0.0; }
  // The wind only ever moves fibres sideways, by an amount that hardly changes across them, so none can fold
  // over or close on itself.
  let along = dot(p, vec2f(0.83, 0.55));
  var side = dot(p, vec2f(-0.55, 0.83));
  side += 10.0 * sin(along / 61.0 + side / 170.0) + 3.5 * sin(along / 23.0 - side / 90.0);
  if (fine) { side += (planar(vec2f(along / 66.0, side / 40.0), 0.6).a - 0.5) * 0.9; }
  // Streaks follow each other in lanes that fade into the next. Ice falls out of the head of each, where the
  // wind has yet to catch up with it, which leaves a hook.
  var streaks = 0.0;
  var hook = 0.0;
  for (var i = 0; i < 2; i++) {
    let lane = floor(side / STREAK_LANE - 0.5) + f32(i);
    let share = 1.0 - abs(side / STREAK_LANE - lane - 0.5);
    let place = along / STREAK_LENGTH + 0.618 * lane;
    let h = starHash(vec3f(lane, floor(place), 3.0));
    let behind = fract(place) * STREAK_LENGTH;
    let reach = STREAK_LENGTH * mix(0.45, 0.95, h.x);
    let head = share * smoothstep(0.0, 5.0, behind);
    streaks += head * mix(0.5, 1.0, h.y) * falloff(0.2 * reach, reach, behind);
    hook += head * (h.z - 0.5) * 12.0 * exp(-behind / 4.0);
  }
  let cover = smoothstep(least, 1.0 - 0.2 * frame.cirrus, patches * 0.6 + 0.1 + streaks * 0.55) * smoothstep(0.0, 0.2, streaks);
  if (cover <= 0.0) { return 0.0; }
  side += hook;
  var fibres = planar(vec2f(along / 60.0, side / 3.6), 0.85).a * 0.5;
  if (fine) {
    fibres += planar(vec2f(along / 36.0, side / 1.5), 0.15).g * 0.3 + planar(vec2f(along / 20.0, side / 0.8), 0.55).a * 0.2;
  } else {
    fibres += 0.25;
  }
  return cover * (0.25 + 1.1 * smoothstep(0.38, 0.72, fibres)) * 0.75;
}

/// Height of the middle of the ice, which rolls by a kilometre and more.
fn iceHeight(p: vec2f) -> f32 {
  return ICE_ALTITUDE + dot(planar(p / 48.0, 0.35).ga - 0.5, vec2f(2600.0, 900.0));
}

/// Radiance of ice that hides everything behind it.
fn iceLight(dir: vec3f) -> vec3f {
  let mu = dot(dir, frame.light);
  let phase = mix(henyeyGreenstein(mu, 0.75), henyeyGreenstein(mu, -0.1), 0.45);
  return directLight(ICE_ALTITUDE) * phase * 0.9 + ambient.sky * 0.7;
}

fn iceSheet(dir: vec3f, end: f32) -> vec2f {
  var hit = intersectShell(dir, ICE_ALTITUDE);
  var t = select(hit.x, hit.y, frame.altitude < ICE_ALTITUDE);
  if (t <= 0.0 || t > end) { return vec2f(0.0); }
  // From the ground the relief would not show. Rays flatter than its slopes would cross it several times,
  // which curls fibres up into marble.
  let relief = smoothstep(3000.0, 6500.0, frame.altitude) * smoothstep(0.0, 0.7, abs(dir.y));
  if (relief > 0.0) {
    for (var i = 0; i < 2; i++) {
      let height = mix(ICE_ALTITUDE, iceHeight(dir.xz * t / 1000.0 + frame.cirrusCamera), relief);
      hit = intersectShell(dir, height);
      let closer = select(hit.x, hit.y, frame.altitude < height);
      if (closer > 0.0) { t = closer; }
    }
  }
  let depth = iceDepth(dir.xz * t / 1000.0 + frame.cirrusCamera, true);
  return vec2f(depth / max(abs(dir.y), 0.12) * ICE_EXTINCTION, t);
}

/// Optical depth of the ice along a ray, its mean distance, and the extinction close to the camera.
fn iceVolume(dir: vec3f, end: f32, noise: f32) -> vec3f {
  let span = slab(dir, ICE_ALTITUDE - ICE_REACH, ICE_ALTITUDE + ICE_REACH);
  let last = min(min(span.y, end), 110000.0);
  let start = max(span.x, 60.0);
  if (span.x < 0.0 || last <= start) { return vec3f(0.0); }
  const STEPS = 8;
  let growth = pow(last / start, 1.0 / f32(STEPS));
  var near = start;
  var tau = 0.0;
  var distance = 0.0;
  var here = 0.0;
  for (var i = 0; i < STEPS && tau < 5.0; i++) {
    let stride = near * (growth - 1.0);
    let t = near + stride * noise;
    near += stride;
    let v = dir * t;
    let p = v.xz / 1000.0 + frame.cirrusCamera;
    let above = altitudeAt(v) - iceHeight(p);
    if (abs(above) > 3.2 * ICE_SPREAD) { continue; }
    // Ice falls out of the veil in trails that the wind shears.
    var depth = iceDepth(p + vec2f(0.83, 0.55) * above * 0.0022, t < 9000.0);
    if (t < 6000.0) {
      let wisps = textureSampleLevel(detailTile, linearRepeat, vec3f(p.x, above / 1000.0, p.y) * vec3f(0.6, 2.2, 0.6), log2(max(t / 400.0, 1.0)));
      depth *= mix(1.0, 2.2 * smoothstep(0.25, 0.8, wisps.g * 0.6 + wisps.b * 0.5), falloff(2000.0, 6000.0, t));
    }
    let extinction = ICE_EXTINCTION * depth * exp(-0.5 * sq(above / ICE_SPREAD)) / (ICE_SPREAD * 2.507);
    if (t < 250.0) { here = max(here, extinction); }
    distance += extinction * stride * t;
    tau += extinction * stride;
  }
  return vec3f(tau, distance / max(tau, 1e-6), here);
}

/// Flashes of single crystals that drift past the camera and happen to mirror the sun.
fn glints(dir: vec3f, mirrored: vec3f) -> f32 {
  let beat = frame.time * 7.0;
  let turn = floor(beat) * 2.4;
  let turned = vec3f(dir.x * cos(turn) - dir.z * sin(turn), dir.y, dir.x * sin(turn) + dir.z * cos(turn));
  let near = exp(-3.5 * distance(dir, frame.light)) + exp(-5.0 * distance(dir, mirrored));
  return starLayer(turned, 90.0, 0.25, 0.15, dir.y).g * sin(PI * fract(beat)) * near;
}

/// The veil of ice: light and opacity. `distance` is where most of it is.
fn ice(dir: vec3f, end: f32, noise: f32, distance: ptr<function, f32>) -> vec4f {
  if (frame.cirrus <= 0.0) { return vec4f(0.0); }
  let within = falloff(ICE_REACH + 600.0, ICE_REACH + 1200.0, abs(frame.altitude - ICE_ALTITUDE));
  // Optical depth, and the distance of most of it.
  var sheet = vec2f(0.0);
  var volume = vec3f(0.0);
  if (within < 1.0) { sheet = iceSheet(dir, end); }
  if (within > 0.0) { volume = iceVolume(dir, end, noise); }
  if (sheet.y + volume.y == 0.0) { return vec4f(0.0); }
  let thin = (1.0 - within) * max(sheet.x, 1e-6) * step(1e-3, sheet.y);
  let deep = within * volume.x;
  *distance = (thin * sheet.y + deep * volume.y) / max(thin + deep, 1e-9);
  let opacity = 1.0 - exp(-(thin + deep));
  // A veil too thin to see is enough for a halo.
  var optics = iceHalo(dir) * 0.5 * (opacity + 0.05 * frame.cirrus);
  let mirrored = frame.light * vec3f(1.0, -1.0, 1.0);
  if (dir.y < 0.0 && frame.light.y > 0.0) {
    // Crystals that lie flat mirror the sun as water would.
    let off = degrees(dir - mirrored);
    optics += 9.0 * opacity * exp(-length(off * vec3f(1.0, 0.4, 1.0)) / 0.7);
  }
  if (volume.z > 1e-5) { optics += 7.0 * min(volume.z * 2500.0, 1.0) * glints(dir, mirrored); }
  return vec4f(iceLight(dir) * opacity + directLight(ICE_ALTITUDE) * optics, opacity);
}

/// How much of the sky small cells fill, which changes over tens of kilometres.
fn cellCover(p: vec2f) -> f32 {
  let regions = planar(p / 262.144 + 0.62, 0.9).g * 0.6 + planar(p / 71.0, 0.4).a * 0.4;
  // Broken weather leaves little room for them, and clear skies are mostly clear up there, too.
  let missing = 0.33 * smoothstep(0.6, 0.85, frame.coverage) + 0.05 * falloff(0.36, 0.55, frame.coverage);
  return smoothstep(0.575, 0.73, regions - missing - besideTempest(p));
}

/// What changes slowly from one cell to the next: where they are looked up, and how thick they get.
struct Rows {
  warp: vec2f,
  // From 0 for small cells to 1 for ones twice as wide.
  size: f32,
  bias: f32,
  edge: f32,
  // From 0 where every cell can be seen to 1 where they are too small to tell apart.
  blur: f32,
}

fn rowsAt(p: vec2f, cover: f32, blur: f32) -> Rows {
  let slow = planar(p / 41.0, 0.25);
  let warp = (slow.ga - 0.5) * 1.6;
  let q = p + warp;
  let rolls = planar(vec2f(dot(q, vec2f(0.74, -0.67)) / 3.1, dot(q, vec2f(0.67, 0.74)) / 13.0) + 0.4, 0.72).ga;
  return Rows(warp, smoothstep(0.35, 0.65, rolls.y), rolls.x * 0.75 + cover * 0.5 - 1.4, smoothstep(0.0, 0.25, cover), blur);
}

/// Thickness of the cells at `p` from 0 to 1: domes in rows, as in the scales of a mackerel, that thin out
/// into a veil at their rims. `t` is how far away they are in metres.
fn cellDepth(rows: Rows, p: vec2f, t: f32) -> f32 {
  // The mean of the noise below.
  var bumps = 0.92;
  if (rows.blur < 1.0) { bumps = mix(cellBumps(rows, p + rows.warp, t), bumps, rows.blur); }
  let dome = saturate((bumps + rows.bias) / 1.05);
  return dome * dome * rows.edge;
}

fn cellBumps(rows: Rows, q: vec2f, t: f32) -> f32 {
  let billows = planar(vec2f(dot(q, vec2f(0.255, -0.231)), dot(q, vec2f(0.291, 0.322))), 0.3);
  let domes = mix(billows.b, billows.r, rows.size);
  let ragged = textureSampleLevel(detailTile, linearRepeat, vec3f(q / 1.3, 0.15), log2(max(t / 6000.0, 1.0)));
  return domes * 1.15 + 0.25 * ragged.r + 0.2 * ragged.g;
}

/// Light that a cell `depth` thick sends along `dir`, where the cells towards the light are `shade` thick.
fn cellLight(dir: vec3f, depth: f32, shade: f32) -> vec3f {
  let tau = CELL_EXTINCTION * (CELL_TOP + CELL_BASE) * depth;
  // Two streams: what is not sent back diffuses through.
  let turned = 0.16 * tau;
  let through = smoothstep(-0.05, 0.05, dir.y * frame.light.y);
  let share = mix(turned, 1.0, through) / (1.0 + turned);
  let relief = clamp(1.0 + 1.6 * (depth - shade), 0.5, 1.6);
  let diffuse = share * relief * max(abs(frame.light.y), 0.3) / PI;
  let direct = cloudPhase(dot(dir, frame.light)) * exp(-tau * mix(0.3, 1.0, through));
  let corona = 1.5 * max(rings(degrees(acos(clamp(dot(dir, frame.light), -1.0, 1.0))), 5.0), vec3f(-0.3)) * exp(-0.6 * tau) * through;
  return directLight(CELL_ALTITUDE) * (diffuse + direct + corona) + mix(ambient.ground, ambient.sky, 0.5 - 0.35 * sign(dir.y));
}

fn towardsLight() -> vec2f { return frame.light.xz / max(abs(frame.light.y), 0.35); }

fn cellSheet(dir: vec3f, end: f32, noise: f32, distance: ptr<function, f32>) -> vec4f {
  let hit = intersectShell(dir, CELL_ALTITUDE);
  let t = select(hit.x, hit.y, frame.altitude < CELL_ALTITUDE);
  if (t <= 0.0 || t > min(end, 160000.0)) { return vec4f(0.0); }
  let p = dir.xz * t / 1000.0 + frame.cirrusCamera;
  let cover = cellCover(p);
  if (cover <= 0.0) { return vec4f(0.0); }
  *distance = t;
  let slant = max(abs(dir.y), 0.1);
  let rows = rowsAt(p, cover, smoothstep(120.0, 400.0, t * frame.pixelAngle / slant));
  var at = p;
  var depth = 0.0;
  if (dir.y < 0.0) {
    // Seen from above, the ray meets the crowns first.
    let lift = -dir.xz / max(slant, 0.3) * CELL_TOP / 1000.0;
    for (var i = 0; i < 4; i++) {
      let height = 1.0 - (f32(i) + noise) / 4.0;
      at = p + lift * height;
      depth = cellDepth(rows, at, t);
      if (depth > height * height) { break; }
    }
  } else {
    depth = cellDepth(rows, p, t);
  }
  let shade = cellDepth(rows, at + towardsLight() * 0.14, t);
  let opacity = 1.0 - exp(-depth * CELL_EXTINCTION * (CELL_TOP + CELL_BASE) / sqrt(slant));
  return vec4f(cellLight(dir, depth, shade) * opacity, opacity) * falloff(80000.0, 160000.0, t);
}

fn cellVolume(dir: vec3f, end: f32, noise: f32, distance: ptr<function, f32>) -> vec4f {
  let span = slab(dir, CELL_ALTITUDE - CELL_BASE, CELL_ALTITUDE + CELL_TOP);
  let last = min(min(span.y, end), 20000.0);
  if (span.x < 0.0 || last <= span.x) { return vec4f(0.0); }
  let sun = directLight(CELL_ALTITUDE);
  let direct = cloudPhase(dot(dir, frame.light));
  var t = span.x + noise * (24.0 + 0.04 * span.x);
  var through = 1.0;
  var light = vec3f(0.0);
  var weight = 0.0;
  // Fine steps left before the march leaps ahead again, and the length of the leap that led to `t`.
  var fine = 0;
  var leap = 0.0;
  // Both change so slowly that they are looked up again only beyond these distances.
  var cover = 0.0;
  var coverKnown = 0.0;
  var rows: Rows;
  var rowsKnown = 0.0;
  for (var i = 0; i < 28 && t < last && through > 0.03; i++) {
    let stride = 24.0 + 0.04 * t;
    // Never so long that it could cross the whole deck.
    let onward = select(min(25.0 + t * (0.2 + 1e-5 * t), (22.0 + 20.0 * noise) / max(abs(dir.y), 1e-3)), 0.0, fine > 0);
    let v = dir * t;
    let p = v.xz / 1000.0 + frame.cirrusCamera;
    if (t > coverKnown) {
      cover = cellCover(p);
      coverKnown = 1.2 * t + 400.0;
    }
    if (cover <= 0.0) {
      t = max(t + stride, coverKnown);
      continue;
    }
    if (t > rowsKnown) {
      rows = rowsAt(p, cover, smoothstep(6000.0, 20000.0, t));
      rowsKnown = 1.03 * t + 80.0;
    }
    let depth = cellDepth(rows, p, t);
    let height = altitudeAt(v) - CELL_ALTITUDE;
    let bulge = sqrt(depth) * select(CELL_BASE, CELL_TOP, height > 0.0) - abs(height);
    if (bulge < -50.0) {
      fine--;
      leap = onward;
      t += max(leap, stride);
      continue;
    }
    let rough = textureSampleLevel(detailTile, linearRepeat, vec3f(p.x, height / 1000.0, p.y) / 0.6, log2(max(t / 1200.0, 1.0)));
    var billows = 130.0 * (rough.r - 0.6) * smoothstep(0.0, 0.15, depth);
    if (t < 1500.0) {
      let fine = textureSampleLevel(detailTile, linearRepeat, vec3f(p.y, height / 1000.0, p.x) / 0.17, log2(max(t / 350.0, 1.0)));
      billows += 40.0 * (fine.r - 0.5) * falloff(700.0, 1500.0, t);
    }
    let inside = bulge + billows;
    let density = smoothstep(0.0, 30.0 + 0.02 * t, inside);
    if (density <= 0.0) {
      fine--;
      leap = onward;
      t += max(leap, stride);
      continue;
    }
    fine = 3;
    if (leap > stride) {
      // Look for the edge.
      t -= leap - stride;
      fine += i32(leap / stride);
      leap = 0.0;
      continue;
    }
    // Cloud between here and the light, which is above or, at dawn, beside the cells.
    let crown = sqrt(cellDepth(rows, p + towardsLight() * 0.1, t)) * CELL_TOP;
    let tau = CORE_EXTINCTION * max(crown + billows - height, 0.0) * smoothstep(-0.1, 0.2, frame.light.y);
    // Slopes that turn away from the light and hollows between the domes are dim, as is what billows fold in.
    let rise = (crown - sqrt(depth) * CELL_TOP) / 100.0;
    let facing = saturate(0.75 - 0.9 * rise) * clamp(1.0 + 1.6 * (rough.r - 0.5), 0.45, 1.25);
    let open = mix(0.45, 1.0, smoothstep(0.0, 0.8, height / CELL_TOP));
    let source = sun * (0.03 + 0.2 * facing * exp(-0.22 * tau) + direct * exp(-tau))
      + mix(ambient.ground, ambient.sky * open, saturate(0.45 + height / CELL_TOP * 0.5));
    let absorbed = through * (1.0 - exp(-CORE_EXTINCTION * density * stride));
    light += absorbed * source;
    weight += absorbed * t;
    through -= absorbed;
    t += stride;
  }
  if (span.x < 15000.0 && min(span.y, end) > 35000.0) {
    // The rest of the deck, edge on.
    let rest = through * smoothstep(0.0, 0.3, cellCover(dir.xz * 28.0 + frame.cirrusCamera)) * falloff(5000.0, 15000.0, span.x) * smoothstep(35000.0, 45000.0, min(span.y, end));
    light += rest * (sun * 0.13 + ambient.sky * 0.8);
    weight += rest * 28000.0;
    through -= rest;
  }
  *distance = weight / max(1.0 - through, 1e-4);
  return vec4f(light, 1.0 - through);
}

fn cells(dir: vec3f, end: f32, noise: f32, distance: ptr<function, f32>) -> vec4f {
  let entry = slab(dir, CELL_ALTITUDE - CELL_BASE, CELL_ALTITUDE + CELL_TOP).x;
  let within = falloff(1400.0, 2200.0, abs(frame.altitude - CELL_ALTITUDE - 100.0)) * falloff(8000.0, 14000.0, entry);
  if (within == 0.0) { return cellSheet(dir, end, noise, distance); }
  let volume = cellVolume(dir, end, noise, distance);
  if (within == 1.0) { return volume; }
  let at = *distance;
  let sheet = cellSheet(dir, end, noise, distance);
  *distance = mix(select(*distance, at, volume.a > 0.0), *distance, step(volume.a, sheet.a));
  return mix(sheet, volume, within);
}

/// A smooth lens of cloud with another on top, that hangs where air streams over a high island.
fn cap(dir: vec3f, end: f32, distance: ptr<function, f32>) -> vec4f {
  // Damp and broken weather has none.
  let dry = falloff(0.7, 0.85, frame.coverage);
  if (frame.cap.w < 100.0 || dry == 0.0) { return vec4f(0.0); }
  var result = vec4f(0.0);
  // A wavy outline, and bars across the wind.
  let toward = normalize(dir * length(frame.cap.xyz) - frame.cap.xyz + vec3f(0.0, 0.0, 1e-3));
  let wavy = textureSampleLevel(detailTile, linearRepeat, toward * vec3f(0.16, 0.0, 0.16) + 0.3, 0.0);
  for (var i = 0; i < 2; i++) {
    let stacked = f32(i);
    let size = vec3f(0.8, 0.075, 1.25) * frame.cap.w * (1.0 - 0.38 * stacked);
    let centre = frame.cap.xyz + vec3f(0.22, 0.095, -0.15) * stacked * frame.cap.w;
    let o = -centre / size;
    let d = dir / size;
    let a = dot(d, d);
    let closest = -dot(o, d) / a;
    let miss = dot(o + d * closest, o + d * closest) * (1.0 + 1.6 * wavy.b * wavy.b);
    if (miss >= 1.0) { continue; }
    let half = sqrt((1.0 - miss) / a);
    let entry = max(closest - half, 0.0);
    let exit = min(closest + half, end);
    if (exit <= entry) { continue; }
    // The underside is almost flat, and layers of air show as ridges around the rim.
    let normal = o + d * entry;
    let at = dir * entry + vec3f(frame.cloudCamera.x, 0.0, frame.cloudCamera.y);
    let ridges = 0.85 + 0.15 * sin(17.0 * normal.y + 9.0 * planar(at.xz / 8192.0, 0.5).g);
    let rim = 1.0 - miss;
    let tau = 0.006 * (exit - entry) * rim * rim * ridges;
    let facing = dot(normalize(normal * vec3f(1.0, 0.45, 1.0)), frame.light);
    let share = mix(0.35 / (1.0 + 0.12 * tau), 1.0, saturate(0.5 + 0.8 * facing)) * ridges;
    let mu = dot(dir, frame.light);
    let light = directLight(frame.altitude + frame.cap.y) * (0.24 * share + 0.4 * min(cloudPhase(mu), 0.45) * exp(-tau)) + mix(ambient.ground, ambient.sky, 0.5 + 0.4 * normal.y);
    let opacity = (1.0 - exp(-tau)) * dry;
    result = over(result, vec4f(light * opacity, opacity));
    *distance = max(entry, 100.0);
  }
  return result;
}

struct HighClouds {
  // Light, and opacity.
  color: vec4f,
  // Of what is seen here, clouds or whatever is behind them.
  distance: f32,
}

/// Puts the air between the camera and a cloud in front of it.
fn hazed(cloud: vec4f, uv: vec2f, distance: f32) -> vec4f {
  let haze = aerialPerspective(uv, distance);
  return vec4f(cloud.rgb * haze.a + haze.rgb * cloud.a, cloud.a);
}

fn highClouds(uv: vec2f, dir: vec3f, end: f32, noise: f32) -> HighClouds {
  var cellsAt = 0.0;
  var capAt = 0.0;
  let lens = cap(dir, end, &capAt);
  let deck = cells(dir, end, noise, &cellsAt);
  var fleet = select(over(lens, deck), over(deck, lens), cellsAt < capAt);
  cellsAt = max(cellsAt, capAt);
  if (fleet.a > 0.0) { fleet = hazed(fleet, uv, cellsAt); }
  let under = frame.altitude < CELL_ALTITUDE;
  if (under && fleet.a > 0.98) { return HighClouds(fleet, cellsAt); }
  var iceAt = 0.0;
  var veil = ice(dir, end, noise, &iceAt);
  veil = mix(veil * exp(-iceAt / 90000.0), hazed(veil, uv, iceAt), smoothstep(3000.0, 6500.0, frame.altitude));
  let color = select(over(veil, fleet), over(fleet, veil), under || iceAt > cellsAt);
  // Cumulus are drawn over whatever is further away than they are, so let as many samples as the deck hides
  // stop at it.
  if (fleet.a > noise) { return HighClouds(color, cellsAt); }
  // Even through dense ice the cumulus and the sea show.
  return HighClouds(color, select(end, iceAt, end > 1e6 && veil.a > 0.3));
}
