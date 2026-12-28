// Traces of the aircraft on the water: of its wash in a low pass, and of its hull.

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
  // Longest stretch between two of them.
  @location(2) @interpolate(flat) stride: f32,
  // Whether water that the tanks let go may still be in the air.
  @location(3) @interpolate(flat) falling: u32,
}

@vertex
fn surfaceVertex(@builtin(vertex_index) i: u32) -> SurfaceVarying {
  let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var wake = vec2u(TRAIL_POINTS, 0u);
  var stride = 1.0;
  var falling = 0u;
  for (var j = 0u; j < TRAIL_POINTS - 1u && trail[j].age < min(WAKE_SECONDS, trail[j + 1u].age); j++) {
    let point = trail[j];
    if (point.immersion + point.pour > 0.0 || wash(altitudeAt(point.position), point.speed) > 0.0) {
      wake = vec2u(min(wake.x, max(j, 1u) - 1u), j + 1u);
    }
    if (point.pour > 0.0 && point.age < 5.0) { falling = 1u; }
    stride = max(stride, distance(point.position.xz, trail[j + 1u].position.xz));
  }
  return SurfaceVarying(vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), uv, wake, stride, falling);
}

struct Wake {
  // Share of the water that is covered in foam.
  foam: f32,
  // How much small ripples roughen the water.
  ruffle: f32,
  // Stirred not long ago, from 0 to 1.
  glow: f32,
  // Foam as it lies on the water, where a hull made it, and bubbles below.
  froth: f32,
  milk: f32,
}

/// Where a point is relative to the path of the aircraft.
struct Abeam {
  // The trail point after which it is, and how far on towards the next one.
  index: u32,
  part: f32,
  // Metres to the right, and behind the aircraft, both along the water.
  right: f32,
  behind: f32,
  // Unit vector along the path.
  ahead: vec2f,
}

/// The part of the trail that is nearest to `p`, with an index of TRAIL_POINTS if that is far away.
fn abeam(p: vec3f, in: SurfaceVarying) -> Abeam {
  var nearest = 75.0;
  var found = Abeam(TRAIL_POINTS, 0.0, 0.0, 0.0, vec2f(0.0));
  let aside = normalize(trail[0].right.xz);
  let heading = vec2f(aside.y, -aside.x);
  // At rest there is no path to speak of, only the hull, around which lies what it has left before.
  let here = p.xz - trail[0].position.xz;
  let astern = -dot(here, heading);
  if (in.wake.x == 0u && trail[0].speed < 0.7 && abs(dot(here, aside)) < aircraft.hull.z + 1.0 &&
    astern > aircraft.hullEnds.x - 1.0 && astern < aircraft.hullEnds.y + 1.0) {
    return Abeam(0u, 0.0, dot(here, aside), astern, heading);
  }
  for (var i = in.wake.x; i < in.wake.y;) {
    let start = trail[i].position.xz;
    let toPoint = p.xz - start;
    // The trail cannot come close before this many more points, allowing for the wake's width.
    let gap = length(toPoint) - in.stride - 20.0 - 3.0 * trail[i].age;
    if (gap > 0.0) {
      i += 1u + u32(gap / (in.stride * 1.05));
      continue;
    }
    let along = trail[i + 1u].position.xz - start;
    let long = max(length(along), 0.01);
    // A wake that has ended has nothing ahead of it.
    if (i > 0u && i == in.wake.x && dot(toPoint, along) < 0.0) {
      nearest = min(nearest, length(toPoint));
      i++;
      continue;
    }
    // Nothing lies far beyond its ends, nor beyond where a hull turned back, apart from the outside of a bend.
    let passed = dot(toPoint, along) / long;
    let past = vec2f(-passed, passed - long) - vec2f(select(1.0, 12.0, i == 0u), select(1.0, 12.0, i + 1u == in.wake.y));
    if (max(past.x, past.y) > 0.3 * abs(dot(toPoint, turned(along / long)))) {
      i++;
      continue;
    }
    // The path goes on straight ahead of the aircraft, where its bow is.
    let h = clamp(passed / long, select(0.0, -12.0 / long, i == 0u), 1.0);
    let off = distance(toPoint, along * h);
    // A slow hull stirs little of what it has left before.
    let reach = select(75.0, aircraft.hull.z + 1.5 + 1.5 * trail[i].speed, trail[i].immersion > 0.0);
    if (off < min(nearest, reach)) {
      nearest = off;
      let ahead = select(-along / long, heading, i == 0u && long < 3.0);
      found = Abeam(i, max(h, 0.0), dot(toPoint, turned(ahead)), trail[0].travelled - trail[i].travelled + h * long, ahead);
    }
    i++;
  }
  return found;
}

/// What a hull does to the water beside where it was as `craft`.
fn hullWake(at: Abeam, craft: TrailPoint, footprint: f32, streaks: vec4f, world: vec2f) -> Wake {
  let age = craft.age;
  let speed = craft.speed;
  let immersion = craft.immersion;
  let half = max(aircraft.hull.z, 0.3);
  // Metres behind its step, and to the side.
  let x = at.behind - aircraft.hull.w;
  let y = abs(at.right);
  let planing = smoothstep(7.0, 18.0, speed);
  let moving = smoothstep(0.5, 4.0, speed);
  let fade = falloff(0.4, 1.0, age / WAKE_SECONDS);

  // The part of the hull that touches the water is short when it planes.
  let bow = (aircraft.hullEnds.x - aircraft.hull.w) * mix(0.35, 0.93, saturate(immersion));
  let stern = (aircraft.hullEnds.y - aircraft.hull.w) * mix(0.1, 0.8, saturate(immersion));
  let forward = sqrt(saturate(1.25 * (x - bow) / max(-bow, 0.1)));
  let outline = half * forward * mix(1.0, 0.45, saturate(x / max(stern, 0.1)));
  let edge = length(vec2f(max(y - outline, 0.0), max(max(bow - x, x - stern), 0.0)));
  let skirt = 0.15 + 0.06 * min(speed, 20.0) * smoothstep(bow, 0.3 * bow, x);
  var foam = exp(-edge / skirt) * (0.4 + 0.6 * moving) * (0.7 + 0.6 * streaks.b);

  // Churned water in the furrow that it leaves, whose foam thins out.
  let width = half * (1.0 + 0.35 * planing) + 0.22 * min(age, 12.0) * moving;
  let core = falloff(0.2, 1.3, y / width) * smoothstep(0.0, 1.0, x + 0.5);
  foam = max(foam, core * moving * (mix(0.2, 0.35, planing) + 0.35 * streaks.b + 0.4 * exp(-1.5 * age)) * exp(-0.12 * age));

  // Where the spray comes down on both sides.
  let reach = half + 0.24 * speed * (0.3 + 0.55 * half);
  let landed = smoothstep(0.3, 1.3, age) * exp(-0.35 * age) * planing * smoothstep(0.0, 0.09, immersion);
  foam = max(foam, landed * smoothstep(half, half + 0.5 * reach, y) * falloff(0.5, 1.25, y / reach) * (0.4 + 0.35 * streaks.b));

  // A burst where it touches down.
  let burst = saturate(craft.impact / 3.0) * exp(-0.4 * age) * smoothstep(bow - 1.0, bow + 2.0, x);
  foam = max(foam, burst * falloff(0.4, 1.0, y / (half + 2.0 + 5.0 * (1.0 - exp(-2.0 * age)))));

  let behind = x - 0.6 * bow;
  // The wave that the bow pushes aside breaks.
  if (behind > 0.0) {
    let arm = 1.3 * exp(-sq((y - half - 0.15 * behind) / (0.4 + 0.08 * behind)));
    foam = max(foam, moving * arm * smoothstep(3.0, 9.0, speed) * smoothstep(0.0, 2.0 * half, behind) * exp(-0.3 * age) * (mix(0.55, 0.25, planing) + 0.5 * streaks.a));
  }
  // It ends in tatters where the hull left the water.
  let met = fade * smoothstep(0.0, 0.6, saturate(immersion / 0.05) + 0.8 * streaks.b - 0.5);
  // A float under the lower wing cuts through the water.
  let dipped = smoothstep(0.03, 0.06, -sign(at.right) * trail[at.index].right.y) * step(1.0, half);
  foam = max(foam, dipped * smoothstep(0.5, 3.0, speed) * smoothstep(-2.5, -1.0, x) * falloff(0.1, 0.8, abs(y - 13.0) - 0.04 * x) * exp(-0.5 * age) * (0.4 + 0.6 * streaks.b));
  let ruffle = moving * core * exp(-0.2 * age) * met;
  foam = min(foam, 1.0) * met;
  let drawnOut = vec2f((trail[0].travelled - at.behind) / 1.7, at.right);
  let milk = met * max(mix(0.25, 0.7, planing) * core * core * moving * exp(-0.25 * age), 0.5 * foam) * 1.8 * smoothstep(0.25, 0.75, streaks.b);
  let laid = froth(drawnOut, world, foam, footprint, 1.0);
  return Wake(0.0, ruffle, exp(-0.3 * age) * (0.2 * foam + 0.5 * laid), laid, milk);
}

/// Seconds in which most of a load of water comes down.
fn fallTime(height: f32) -> f32 { return 0.13 * (sqrt(64.0 + 20.0 * height) - 8.0); }

/// A load of water after a fall of `height`, `behind` the aircraft: how much passes there, and since when.
fn fallen(at: Abeam, height: f32, behind: f32) -> vec2f {
  let fall = fallTime(height);
  let source = trail[0].travelled - behind - trail[at.index].speed * 1.6 * (1.0 - exp(-fall / 1.6));
  if (source > trail[0].travelled) { return vec2f(0.0); }
  var i = at.index;
  while (i > 0u && trail[i].travelled < source) { i--; }
  while (i < TRAIL_POINTS - 2u && trail[i + 1u].travelled > source) { i++; }
  let newer = trail[i];
  let older = trail[i + 1u];
  let part = saturate((newer.travelled - source) / max(newer.travelled - older.travelled, 0.1));
  let load = trailBetween(i, part);
  return vec2f(load.pour, load.age - fall);
}

/// Foam that a load of water leaves where it comes down, on a scale from 0 to 1.
fn carpet(at: Abeam) -> f32 {
  let height = altitudeAt(trail[at.index].position);
  if (height > 150.0) { return 0.0; }
  let load = fallen(at, height, at.behind);
  let width = 2.5 + 0.09 * height;
  let fall = fallTime(height);
  let drift = 0.4 * fall * fall / (1.0 + fall) * dot(frame.wind, turned(at.ahead));
  return load.x * smoothstep(-0.3, 0.6, load.y) * exp(-0.22 * max(load.y, 0.0)) * falloff(0.3, 1.2, abs(at.right - drift) / width) * falloff(50.0, 150.0, height);
}

/// Share of the sunlight that gets past the water in the air.
fn curtainShade(p: vec3f, in: SurfaceVarying) -> f32 {
  let at = abeam(p, in);
  if (at.index == TRAIL_POINTS) { return 1.0; }
  // The ray towards the light meets the curtain below the path of the aircraft.
  let height = altitudeAt(trail[at.index].position);
  let aside = dot(frame.light.xz, turned(at.ahead));
  let far = clamp(-at.right / (aside + select(-0.05, 0.05, aside > 0.0)), 0.0, height / max(frame.light.y, 0.05));
  let load = fallen(at, height - far * frame.light.y, at.behind - far * dot(frame.light.xz, at.ahead));
  let width = 2.0 + 0.05 * height;
  return 1.0 - 0.75 * load.x * smoothstep(-0.15, 0.15, load.y) * exp(-0.8 * max(load.y, 0.0)) * falloff(0.4, 1.3, abs(at.right + far * aside) / width);
}

fn wakeAt(p: vec3f, in: SurfaceVarying, footprint: f32) -> Wake {
  let at = abeam(p, in);
  if (at.index == TRAIL_POINTS) { return Wake(0.0, 0.0, 0.0, 0.0, 0.0); }
  let craft = trailBetween(at.index, at.part);
  let age = craft.age;
  let strength = wash(altitudeAt(craft.position), craft.speed);
  let off = abs(at.right);
  // Distance along the path makes a coordinate that is continuous around bends.
  let travelled = trail[0].travelled - at.behind;
  let drawnOut = vec3f(travelled / 50.0, at.right / 26.0, 0.35);
  let streaks = textureSampleLevel(detailTile, linearRepeat, drawnOut, log2(max(footprint * 5.0, 1.0)));

  if (craft.immersion > 0.0) {
    return hullWake(at, craft, footprint, streaks, p.xz + frame.worldCamera);
  }

  let splashed = carpet(at);
  // Thrown aside at once, then spreading at the pace of small waves.
  let edge = 3.0 + 9.0 * (1.0 - exp(-age * craft.speed / 20.0)) + 2.6 * age;
  let across = off / edge;
  let arrival = smoothstep(0.0, 0.02, age);
  let fade = strength * arrival * falloff(0.3, 1.0, age / WAKE_SECONDS);
  let streak = streaks.b;
  let arm = exp(-sq((across - 0.86) * 4.0)) * exp(-age * 0.08);
  let churn = falloff(0.35, 1.0, across) * exp(-age * 0.3) * smoothstep(0.3, 0.6, streak);
  let foam = fade * min(arm * (0.35 + 0.7 * streak) + 0.65 * churn, 0.78);
  let glow = exp(-age * 0.35) * (foam + 0.35 * fade * falloff(0.5, 1.0, across) * streak);
  let world = p.xz + frame.worldCamera;
  return Wake(foam, max(fade * falloff(0.8, 1.15, across), splashed), max(glow, splashed), froth(world, world, splashed * (0.7 + 0.5 * streak), footprint, 1.0), 0.6 * splashed);
}
