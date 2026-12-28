// Reads back what the simulation needs to know about the world around the aircraft.

struct ProbeAt {
  position: vec3f,
  // How fast the aircraft turns to the right, in rad/s.
  turn: f32,
  // Its velocity in m/s.
  velocity: vec3f,
  // Acceleration in m/s² that its hardest turns and pull-ups reach.
  agility: f32,
}

struct ProbeOut {
  land: f32,
  cloud: f32,
  rise: f32,
  // Height of the sea, and its rise per metre along x and z.
  sea: vec3f,
  lower: f32,
  // Slopes of the climbs that clear the land in several turns.
  detours: array<f32, TURNS>,
}

// How far ahead to look for rising land, in seconds, and the height to clear it by, in metres.
const OUTLOOK = 7.0;
const OUTLOOK_STEPS = 24;
const MARGIN = 45.0;
// Metres by which one side has to be lower than the other to be preferred without a doubt.
const CLEARLY = 80.0;
// The same for the last way out of a valley, the turns to try, and seconds to react.
const DETOUR = 4.0;
const DETOUR_MARGIN = 25.0;
const TURNS = 7u;
const REACTION = 0.6;
// Seconds before the rock around an arch at which a pilot has to be on the way through, and before its
// surroundings from which on it is too late to climb over it instead.
const ALIGNED = 3.0;
const COMMITTED = 1.0;

var<uniform> probeAt: ProbeAt;
var<storage, read_write> probeOut: ProbeOut;

/// `room` for `landAt` ahead: a pilot can still correct a path that would hit the rock of an arch by a few
/// metres, and a hard pull-up would end in its roof once it is close.
fn archRoom() -> f32 {
  return select(-15.0, -1e3, archAhead(probeAt.position + probeAt.velocity * COMMITTED, vec3f(0.0)) >= 0);
}

/// Turns a direction on the map by an angle in radians.
fn towardsRight(angle: f32) -> mat2x2f { return mat2x2f(cos(angle), sin(angle), -sin(angle), cos(angle)); }

/// Slope of the climb that clears the land in one of several turns. Land that a pull-up could still clear if it
/// started later does not count.
fn detourSlope(i: u32) -> f32 {
  let p = probeAt.position;
  let speed = max(length(probeAt.velocity.xz), 1.0);
  let radius = speed * speed / probeAt.agility;
  let stretch = speed * DETOUR / f32(OUTLOOK_STEPS);
  let room = archRoom();
  let bend = (f32(i) / f32(TURNS - 1u) * 2.0 - 1.0) * stretch / radius;
  let turn = towardsRight(bend);
  var heading = probeAt.velocity.xz / speed;
  var q = p;
  var slope = -100.0;
  for (var j = 1; j <= OUTLOOK_STEPS; j++) {
    q += vec3f(heading.x, probeAt.velocity.y / speed, heading.y) * stretch;
    heading = turn * heading;
    let height = landAt(q, room);
    let above = height + DETOUR_MARGIN - altitudeAt(p);
    let travelled = stretch * f32(j);
    if (height > 0.0 && above > 0.0 && travelled < speed * REACTION + sqrt(2.0 * radius * above)) {
      slope = max(slope, above / travelled);
    }
  }
  return slope;
}

/// One invocation for each turn, and the last for all else, as one alone would keep the others waiting.
@compute @workgroup_size(8)
fn probeMain(@builtin(local_invocation_index) i: u32) {
  if (i < TURNS) {
    probeOut.detours[i] = detourSlope(i);
    return;
  }
  let p = probeAt.position;
  let cloudAt = clipAt(toCloudSpace(p), clipLevel(p, 0.0));
  let room = archRoom();
  let speed = length(probeAt.velocity.xz);
  let stretch = OUTLOOK / f32(OUTLOOK_STEPS);
  let turn = towardsRight(probeAt.turn * stretch);
  var rise = -100.0;
  var lower = 0.0;
  var way = probeAt.velocity;
  var q = p;
  for (var i = 1; i <= OUTLOOK_STEPS; i++) {
    let time = stretch * f32(i);
    q += way * stretch;
    way = vec3f(turn * way.xz, way.y).xzy;
    let aside = vec3f(-way.z, 0.0, way.x) * time * 0.6;
    lower += max(landAt(q - aside, room), 0.0) - max(landAt(q + aside, room), 0.0);
    let height = landAt(q, room);
    if (height > 0.0 && (time < ALIGNED || archAhead(q, vec3f(0.0)) < 0)) {
      rise = max(rise, (height + MARGIN - altitudeAt(p)) / max(speed * time, 1.0));
    }
  }
  probeOut.land = landAt(p, 1.0);
  probeOut.cloud = textureSampleLevel(clipField, linearRepeat, cloudAt, 0.0).g;
  probeOut.rise = rise;
  probeOut.sea = (swell(p.xz, HULL_WAVES, 3u) * shelter(-landHeight(p))).zxy;
  probeOut.lower = clamp(lower / (CLEARLY * f32(OUTLOOK_STEPS)), -1.0, 1.0);
}
