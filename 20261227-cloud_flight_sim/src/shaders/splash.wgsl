// Water in the air: what a hull throws up, what drips off it, and what falls out of the tanks. Nothing is
// simulated. Where a drop is follows from when it left the aircraft, which its number tells.

const GRAVITY = 9.81;
// How often clots of spray leave, of which there are CLOTS.
const CLOT_INTERVAL = 0.0025;
// The same for the LUMPS of a load of water.
const LUMP_INTERVAL = 0.003;
// So many lumps in a row lie side by side across the load, each half of them together as a finger.
const ROW = 16;

struct SplashVarying {
  @builtin(position) position: vec4f,
  // Relative to the camera.
  @location(0) at: vec3f,
  @location(1) corner: vec2f,
  @location(2) @interpolate(flat) opacity: f32,
  // From 0 for what holds together to 1 for mist and rain.
  @location(3) @interpolate(flat) broken: f32,
  // From 0 for white water to 1 for clear.
  @location(4) @interpolate(flat) clear: f32,
  // Light of the sun, which the water between it and here takes away.
  @location(5) sunlight: vec3f,
  // Metres across and along the streaks, and which part of the pattern.
  @location(6) flow: vec3f,
  // Light of the sky, as far as the water leaves it open.
  @location(7) sky: vec3f,
  // Metres between the droplets that it tears into, or 0 where none show.
  @location(8) @interpolate(flat) grain: f32,
}

/// The aircraft at a time in the past, and which way it went.
struct Moment {
  craft: TrailPoint,
  ahead: vec3f,
}

fn momentAt(age: f32) -> Moment {
  var i = 0u;
  while (i < TRAIL_POINTS - 2u && trail[i + 1u].age < age) { i++; }
  let newer = trail[i];
  let older = trail[i + 1u];
  let part = (age - newer.age) / max(older.age - newer.age, 1e-3);
  if (part > 1.0) { return Moment(); }
  return Moment(trailBetween(i, part), normalize(newer.position - older.position + vec3f(0.0, 0.0, 1e-5)));
}

/// Way of something thrown that the air slows down within about `drag` seconds.
fn thrown(velocity: vec3f, drag: f32, age: f32) -> vec3f {
  let pace = drag * (1.0 - exp(-age / drag));
  return velocity * pace - vec3f(0.0, GRAVITY * drag * (age - pace), 0.0);
}

/// Its velocity by then.
fn slowed(velocity: vec3f, drag: f32, age: f32) -> vec3f {
  let left = exp(-age / drag);
  return velocity * left - vec3f(0.0, GRAVITY * drag * (1.0 - left), 0.0);
}

/// The number of what left the aircraft before `index` others, at intervals in seconds.
fn numbered(interval: f32, index: u32) -> i32 { return i32(floor(frame.time / interval)) - i32(index); }

fn random(number: i32, salt: u32) -> vec4f { return vec4f(scramble(vec4u(bitcast<u32>(number), salt, 77u, 5u))) / 16777216.0; }

/// Height of the water at the hull, relative to the aircraft.
fn waterline(immersion: f32) -> f32 { return mix(aircraft.hull.x, aircraft.hull.y, immersion); }

/// How hard a hull throws up water, from 0 to 1.
fn planing(craft: TrailPoint) -> f32 {
  return smoothstep(4.0, 13.0, craft.speed) * smoothstep(0.0, 0.09, craft.immersion);
}

/// How far ahead of the middle of the aircraft the water leaves the hull: at its step when it planes, and near
/// its bow while it ploughs.
fn thrownFrom(immersion: f32) -> f32 {
  return mix(-aircraft.hull.w, -0.62 * aircraft.hullEnds.x, smoothstep(0.3, 0.8, immersion));
}

/// Pace of what a hull throws up. One that is large or ploughs displaces more than one that is small or planes.
fn vigour(craft: TrailPoint) -> f32 {
  return craft.speed * (0.3 + 0.55 * aircraft.hull.z) * mix(1.0, 1.7, smoothstep(0.3, 0.8, craft.immersion));
}

struct Drop {
  // Its middle relative to the camera, and its velocity.
  at: vec3f,
  velocity: vec3f,
  radius: f32,
  // How many times its radius its way through the air may draw it out.
  drawnOut: f32,
  opacity: f32,
  broken: f32,
  clear: f32,
  // Where it left the aircraft.
  source: Moment,
  // Metres from the middle of what it holds together with, and what tells that apart.
  within: vec3f,
  seed: f32,
}

/// Clots of spray around the hull: off both chines, behind the probes, where it touches down and where
/// water runs off.
fn clot(number: i32) -> Drop {
  var out: Drop;
  let age = frame.time - f32(number) * CLOT_INTERVAL;
  let moment = momentAt(age);
  let craft = moment.craft;
  let half = aircraft.hull.z;
  let dice = random(number, 1u);
  let more = random(number, 2u);
  let side = select(-1.0, 1.0, (number & 1) == 1);
  // Several in a row go the same way, as a ligament of the sheet.
  let jet = random(number >> 4u, 6u + u32(number & 1));
  let strength = planing(craft);
  let burst = saturate(craft.impact / 2.5);
  var start = vec3f(0.0);
  var velocity = vec3f(0.0);
  var size = 1.0;
  out.seed = more.z;
  out.clear = 1.0;
  out.drawnOut = 2.0;
  out.broken = saturate(1.8 * age);
  if (craft.scoop > 0.0 && dice.w < 0.35) {
    // Plumes behind the probes.
    start = vec3f(side * 0.35, waterline(craft.immersion), -0.9);
    velocity = craft.speed * vec3f(side * 0.05 * dice.x, 0.17 + 0.13 * dice.y, 0.35 * dice.z);
    out.opacity = 0.8 * strength * craft.scoop;
  } else if (strength > 0.0 || burst > 0.0) {
    let rise = mix(dice.x, jet.x, 0.4);
    start = vec3f(side * half, waterline(craft.immersion), thrownFrom(craft.immersion) + mix(2.2, 3.5, craft.immersion) * half * (dice.y - 0.3 * craft.immersion));
    velocity = vigour(craft) * (0.65 + 0.25 * jet.y + 0.2 * dice.z + 0.3 * more.w * more.w) * vec3f(side * mix(0.34, 0.15, rise), mix(0.06, 0.32, rise), mix(0.1, 0.4, rise));
    velocity += 0.4 * craft.impact * half * vec3f(side * 3.8 * dice.y, 2.0 + 3.2 * dice.z, 0.0);
    out.opacity = max(0.55 * strength, burst);
    size = 1.0 + burst;
  } else if (craft.drip > 0.03) {
    // In strings from the step, the keel and the chines, less and less.
    let z = select(mix(aircraft.hullEnds.x * 0.6, aircraft.hullEnds.y * 0.8, floor(dice.x * 14.0) / 14.0), aircraft.hull.w, more.w < 0.55);
    let runs = floor(dice.y * 6.0) / 6.0;
    start = vec3f(side * half * runs, mix(aircraft.hull.x, aircraft.hull.y, 0.6 * runs + 0.3 * step(aircraft.hull.w, z)), -z);
    velocity = vec3f(0.6 * (more.z - 0.5), -0.5, 0.93 * craft.speed);
    out.opacity = 0.75 * step(dice.w, 2.0 * craft.drip) * min(2.0 * craft.drip, 1.0);
    out.drawnOut = 9.0;
    size = 0.12;
  } else { return out; }
  let sides = craft.right;
  let turned = sides * velocity.x + vec3f(0.0, velocity.y, 0.0) + moment.ahead * velocity.z;
  let drag = (0.3 + 0.35 * half) * (0.6 + 0.8 * more.x);
  let begun = craft.position + sides * start.x + vec3f(0.0, start.y, 0.0) + moment.ahead * start.z;
  out.at = begun + thrown(turned, drag, age) + vec3f(frame.wind.x, 0.0, frame.wind.y) * 0.3 * age * age;
  out.velocity = slowed(turned, drag, age);
  // Strings hang from the hull, wherever their drops are going.
  if (size < 1.0) { out.velocity = 2.0 * (out.velocity - moment.ahead * craft.speed); }
  out.radius = size * (0.05 + 0.15 * half + (0.1 + 0.55 * half) * (1.0 - exp(-1.6 * age))) * (0.6 + 0.8 * more.y);
  out.opacity *= falloff(0.5, 1.0, age / (f32(CLOTS) * CLOT_INTERVAL)) * exp(-1.1 * age);
  return out;
}

/// Lumps of the water that falls out of the tanks. The largest keep the speed of the aircraft for longest and
/// fall fastest, and the smallest stay behind as mist.
fn lump(number: i32) -> Drop {
  var out: Drop;
  let age = frame.time - f32(number) * LUMP_INTERVAL;
  let moment = momentAt(age);
  let craft = moment.craft;
  if (age < 0.0 || craft.pour <= 0.0) { return out; }
  let dice = random(number, 3u);
  let more = random(number, 4u);
  let finger = random(number >> 3u, 5u);
  // Each finger reaches down a different way, but not far from the ones beside it.
  let row = number >> 3u;
  let place = (f32((5 * number + 3 * row) & 7) + dice.x) / 8.0;
  let weight = pow(place, 0.65) * (0.72 + 0.1 * sin(0.6 * f32(row)) + 0.1 * sin(0.23 * f32(row)) + 0.12 * (finger.x - 0.5));
  let drag = mix(0.3, 2.0, weight * weight);
  let across = 2.0 * (f32(number & (ROW - 1)) + dice.y) / f32(ROW) - 1.0;
  let velocity = moment.ahead * craft.speed * mix(0.9, 1.0, weight) - vec3f(0.0, mix(1.0, 11.0, weight), 0.0)
    + craft.right * (1.9 * across + 1.8 * (finger.y - 0.5));
  let start = 0.85 * craft.right * across + moment.ahead * (2.2 * dice.z - 1.4);
  let breeze = vec3f(frame.wind.x, 0.0, frame.wind.y) * 0.4 * age * age / (1.0 + age);
  let way = thrown(velocity, drag, age);
  out.at = craft.position + vec3f(0.0, aircraft.hull.x + 0.3, 0.0) + moment.ahead * 1.1 + start + way + breeze;
  out.within = start * (1.0 + age);
  out.seed = finger.z;
  out.source = moment;
  out.velocity = slowed(velocity, drag, age);
  out.broken = smoothstep(0.3, 2.4, age);
  out.clear = mix(0.5, 0.9, weight) * out.broken;
  out.drawnOut = 0.4 + 3.6 * smoothstep(0.4, 1.8, age);
  out.radius = (0.45 + mix(4.0, 1.5, weight) * (1.0 - exp(-0.9 * age))) * (0.4 + 0.9 * more.y * more.y);
  out.opacity = craft.pour * exp(-mix(1.7, 0.4, weight) * max(age - 0.4, 0.0)) * falloff(0.6, 1.0, age / (f32(LUMPS) * LUMP_INTERVAL));

  let below = max(landHeight(out.at), 0.0) - altitudeAt(out.at);
  if (below > 0.0) {
    // It bursts where it lands, and its mist rolls out over the ground.
    let since = below / max(-out.velocity.y, 3.0);
    let rolled = 1.0 - exp(-1.5 * since);
    let away = 7.0 * (more.xz - 0.5) * vec2f(rolled) - out.velocity.xz * (since - 0.3 * rolled);
    out.radius *= 1.0 + 1.3 * rolled;
    out.at += vec3f(away.x, below + (0.3 + 0.8 * more.w * rolled) * out.radius, away.y);
    out.velocity = vec3f(0.0, 1.0, 0.0);
    out.drawnOut = 0.0;
    out.broken = 1.0;
    out.clear = 0.0;
    out.opacity = max(out.opacity, 0.6 * craft.pour * weight) * exp(-1.1 * since);
  } else {
    // Rain hangs down in shafts.
    let sideways = 1.0 - 0.95 * smoothstep(0.1, 1.3, age);
    out.velocity *= vec3f(sideways, 3.0, sideways);
  }
  return out;
}

/// Shares of the light of the sun and of the sky that a load of water lets through to a point in it, which was
/// let go `age` seconds ago.
fn buried(p: vec3f, moment: Moment, age: f32) -> vec2f {
  let craft = moment.craft;
  let at = p - craft.position - vec3f(0.0, aircraft.hull.x, 0.0);
  let behind = max(craft.speed * age - dot(at, moment.ahead), 0.0);
  let since = behind / max(craft.speed, 1.0);
  // Below the mist on top, and behind the front of what falls fastest.
  let below = max(-at.y - 2.0 * since, 0.0) + 0.3;
  let fallen = (sqrt(81.0 + 19.6 * max(-at.y, 0.0)) - 9.0) / 9.8;
  let front = max(behind - 0.19 * craft.speed * fallen * fallen, 0.0) + 0.3;
  let aside = dot(craft.right, frame.light);
  let wide = 1.6 + 2.4 * since;
  let side = max(wide - sign(aside) * dot(at, craft.right), 0.1);
  let depth = min(min(side / max(abs(aside), 0.02), below / max(frame.light.y, 0.02)), front / max(dot(moment.ahead, frame.light), 0.02));
  let thick = 1.7 / (1.0 + since);
  return vec2f(0.88 * exp(-thick * depth) + 0.12 * exp(-0.25 * thick * depth), 0.35 + 0.65 * exp(-0.2 * thick * below));
}

@vertex
fn splashVertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> SplashVarying {
  var out: SplashVarying;
  out.position = vec4f(0.0, 0.0, -1.0, 1.0);
  // What is further away comes first: the newest from behind, else the oldest, and of a finger the far side.
  let place = trail[0].position;
  let right = trail[0].right;
  let ahead = dot(place, vec3f(right.z, 0.0, -right.x)) < 0.0;
  var drop: Drop;
  var number = numbered(CLOT_INTERVAL, select(instance, CLOTS - 1u - instance, ahead));
  if (instance < CLOTS) {
    drop = clot(number);
  } else {
    let index = instance - CLOTS;
    number = numbered(LUMP_INTERVAL, select(index, LUMPS - 1u - index, ahead)) ^ select(0, ROW - 1, (dot(place, right) < 0.0) != ahead);
    drop = lump(number);
  }
  if (drop.opacity <= 0.004) { return out; }
  let range = length(drop.at);
  let toCamera = -drop.at / range;
  // Drawn out along its way through the air, its head in front.
  let seen = drop.velocity - toCamera * dot(drop.velocity, toCamera);
  let axis = normalize(seen + 1e-4 * frame.up);
  let across = cross(axis, toCamera);
  let corner = vec2f(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0;
  let offset = corner * vec2f(drop.radius, drop.radius + min(0.09 * length(seen), drop.drawnOut * drop.radius));
  out.at = drop.at + across * offset.x + axis * offset.y;
  out.flow = vec3f(vec2f(dot(drop.within, across), dot(drop.within, axis)) + offset, 7.0 * drop.seed);
  out.corner = corner;
  out.broken = drop.broken;
  out.clear = drop.clear;
  // Dissolves before it reaches the lens.
  out.opacity = drop.opacity * smoothstep(0.5 * drop.radius, 1.5 * drop.radius + 1.5, range);
  var light = vec2f(1.0);
  if (instance >= CLOTS) { light = buried(out.at, drop.source, frame.time - f32(number) * LUMP_INTERVAL); }
  out.sky = light.y * skyOver(out.at);
  // Never finer than a pixel can show.
  out.grain = select(0.0, exp2(ceil(log2(max(3.0 * range * frame.pixelAngle, 0.03)))), instance < CLOTS);
  out.sunlight = light.x * directLight(frame.altitude) * cloudShadow(out.at);
  out.position = project(out.at);
  return out;
}

@fragment
fn splashFragment(in: SplashVarying) -> @location(0) vec4f {
  let radial = dot(in.corner, in.corner);
  if (radial >= 1.0) { discard; }
  let dir = normalize(in.at);
  let mu = dot(dir, frame.light);
  let mip = log2(max(length(in.at) * frame.pixelAngle * TILE_SIZE, 1.0));
  // Streaks along the fall, ever longer and finer. What has landed has none.
  let streak = select(sqrt(in.clear), 0.6 * sqrt(in.broken), in.grain > 0.0);
  let streaky = vec3f(in.flow.x, in.flow.y * mix(0.7, 0.1, streak), in.flow.z) * (1.0 + 2.5 * in.clear);
  let coarse = textureSampleLevel(detailTile, linearRepeat, streaky / 6.0, mip - 2.6 + 1.8 * in.clear).r;
  let fine = textureSampleLevel(detailTile, linearRepeat, streaky.zxy / 1.7, mip - 0.8 + 1.8 * in.clear);
  let shape = 0.4 * coarse + 0.35 * fine.r + 0.25 * fine.g - 0.5;
  // Its head is sharp, and its tail fades.
  let body = (1.0 - radial) * smoothstep(-1.0, 0.2, in.corner.y);
  let thick = body - 0.22 + 0.05 * in.broken + 3.0 * shape;
  var density = smoothstep(0.0, 0.7 + 1.2 * in.broken, thick) * falloff(0.6, 1.0, radial);
  // Clear water shows where it is torn, at its rims.
  density *= mix(1.0, 0.2 + 0.7 * falloff(0.1, 0.6, thick), in.clear);
  var spark = 0.0;
  if (in.grain > 0.0) {
    // A thin sheet that tears at its rim into droplets, drawn out by their speed.
    var grid = in.flow.xy / in.grain * vec2f(1.0, 0.45);
    // No two rows line up.
    grid.x += 0.618 * floor(grid.y);
    let dice = random(i32(floor(grid.x)) + i32(100.0 * in.flow.z), bitcast<u32>(i32(floor(grid.y))));
    let off = fract(grid) - 0.3 - 0.4 * dice.xy;
    // Mostly fine, with a few large ones.
    let size = 0.045 + 0.19 * sq(sq(dice.z));
    let share = 0.6 * (1.0 - radial) + 4.0 * shape;
    spark = falloff(0.4 * size, 1.3 * size, length(off)) * step(dice.w, share) * (1.0 - 0.6 * in.broken);
    // Once torn, it is hardly more than those.
    let film = 0.5 * smoothstep(0.2, 0.9 + in.broken, thick) * falloff(0.3, 1.0, radial) * (1.0 - 0.85 * in.broken);
    density = max(film, spark);
  }
  let alpha = in.opacity * density * smoothstep(0.0, 0.6, clearance(in.at));
  if (alpha < 0.004) { discard; }
  let facing = domed(in.corner, dir);
  let lit = clamp(0.65 + 0.3 * dot(facing, frame.light) + 2.8 * shape, 0.0, 1.5);
  // Water is clear, so what is thin glows against the light, and what is thick is as white as a cloud.
  let glow = henyeyGreenstein(mu, 0.8) * (1.0 - 0.7 * alpha);
  var color = in.sunlight * ((0.16 + 0.14 * max(frame.light.y, 0.0)) * lit + (1.4 + 4.0 * spark) * glow) + in.sky * (0.4 + 1.1 * lit);
  color += frame.night * (lampLight(in.at) * 0.25 + PLANKTON * 0.03 * exp(-4.0 * in.broken - 0.3 * altitudeAt(in.at)));
  return vec4f(color, 1.0) * alpha;
}
