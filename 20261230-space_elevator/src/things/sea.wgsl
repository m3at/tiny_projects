// What the port and boats do to the sea: foam where waves meet walls, the light of lamps, which wavelets stretch into
// long, broken streaks, and wakes. Drawn over the backdrop, on the level of the sea.

struct Lamp {
  // On the ground plan of the port, metres.
  at: vec3f,
  // Radiance times area, for lamps at their usual level.
  power: f32,
  tint: vec3f,
  // 1 if the ring of the port hides it from the sea outside.
  within: f32,
}
/// Those of the port, and after them one for each boat.
var<storage, read> lampList: array<Lamp>;
/// Course to the east and south, one over the radius of the turn to the right, metres per second.
var<storage, read> boatList: array<vec4f>;

// What an instance draws.
const FOAM = 0u;
const STREAK = 1u;
const WAKE = 2u;
const GLOW = 3u;

const WALLS = 3u;
const WALL_STEPS = 128u;
const STREAK_STEPS = 10u;

struct SeaVarying {
  @builtin(position) position: vec4f,
  @location(0) p: vec3f,
  // For foam: metres from the wall, metres along it. For wakes: metres behind the boat and aside. For a glow: pixels.
  @location(1) wall: vec2f,
  // Which lamp or boat.
  @location(2) @interpolate(flat, either) which: u32,
  @location(3) @interpolate(flat, either) kind: u32,
  // Air and clouds before boats, or the light of a glow.
  @location(4) @interpolate(flat, either) through: vec3f,
  @location(5) @interpolate(flat, either) light: vec3f,
}

const NOWHERE = SeaVarying(vec4f(0.0, 0.0, 2.0, 1.0), vec3f(0.0), vec2f(0.0), 0u, 0u, vec3f(0.0), vec3f(0.0));
/// Metres beyond which a streak is part of the glow.
const STREAK_SEEN = 3500.0;
const WAKE_SEEN = 14000.0;
const WAKE_LENGTH = 150.0;
/// By how much the arms of a wake spread, metres per metre.
const WAKE_SPREAD = 0.23;

/// The wake of a boat, along the way that it came.
fn wakeVertex(boat: u32, step: f32, side: f32) -> SeaVarying {
  let course = boatList[boat];
  let stern = lampList[arrayLength(&lampList) - arrayLength(&boatList) + boat].at.xz + frame.origin.xz;
  let distance = length(vec3f(stern.x, frame.origin.y, stern.y));
  if (distance > WAKE_SEEN) { return NOWHERE; }
  let behind = -9.0 + (WAKE_LENGTH + 9.0) * sq(step / f32(STREAK_STEPS));
  let turned = -behind * course.z;
  let ahead = vec2f(course.x * cos(turned) - course.y * sin(turned), course.y * cos(turned) + course.x * sin(turned));
  let wide = 4.0 + WAKE_SPREAD * max(behind, 0.0) + 3.0 * distance * frame.pixelAngle;
  let aside = wide * (side * 2.0 - 1.0);
  // Half way through its turn, the chord points along the course there.
  let chord = normalize(course.xy + ahead);
  let q = stern - chord * behind + vec2f(-ahead.y, ahead.x) * aside;
  let p = vec3f(q.x, frame.origin.y + lampList[arrayLength(&lampList) - arrayLength(&boatList) + boat].at.y - BOAT_LAMP, q.y);
  let air = airBefore(vec3f(stern.x, p.y, stern.y));
  return SeaVarying(project(p), p, vec2f(behind, aside), boat, WAKE, air.through, air.light);
}
/// Metres of a boat's lamp above the sea, as in fleet.ts.
const BOAT_LAMP = 4.6;

/// A boat from afar: its lamp, and by day the hull, smaller than a pixel.
fn glowVertex(boat: u32, corner: vec2f) -> SeaVarying {
  let lamp = lampList[arrayLength(&lampList) - arrayLength(&boatList) + boat];
  let p = lamp.at + frame.origin;
  let distance = length(p);
  // From near, the globe itself is large enough.
  if (distance < 60.0) { return NOWHERE; }
  let air = airBefore(p);
  let pixel = sq(distance * frame.pixelAngle);
  // Eyes find a point of light in the dark that a lens would miss.
  let found = (1.2 + pow(min(distance, 25e3) / 2200.0, 1.7)) * falloff(12e3, 24e3, frame.altitude);
  var light = pow(lamp.tint, vec3f(1.35)) * lampLevel() * lamp.power * scene.portLamps * found / pixel;
  // White paint, 14 m² of it.
  let sun = thingLight[2].rgb;
  light += smoothstep(1500.0, 3000.0, distance) * smoothstep(0.0, 0.15, frame.sun.y) * 0.6 / PI * (lightFromAbove() + 0.6 * sun) * min(14.0 / pixel, 1.0);
  var position = project(p);
  position = vec4f(position.xy + corner * 4.0 * 2.0 / frame.displaySize * position.w, position.zw);
  return SeaVarying(position, p, corner * 4.0, boat, GLOW, air.through, light * air.through);
}

/// Slopes of the sea, their standard deviation, outside and in the lagoon.
fn roughness(r: f32) -> f32 { return mix(0.135, 0.075, smoothstep(178.0, 172.0, r)); }

@vertex
fn seaVertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) i: u32) -> SeaVarying {
  let step = f32(vertex / 2u);
  let side = f32(vertex % 2u);
  if (i < WALLS) {
    // Outside of the ring, along its steps, around the island.
    let radius = select(select(64.2, 173.8, i == 1u), 199.9, i == 0u);
    let out = select(1.0, -1.0, i == 1u);
    // The ring is open to the south.
    let gap = select(0.0, 0.147, i < 2u);
    let a = PI * 0.5 + gap + step / f32(WALL_STEPS) * (2.0 * PI - 2.0 * gap);
    let away = side * 7.0 - 0.4;
    let r = radius + out * away;
    let p = frame.origin + vec3f(cos(a) * r, 0.03, sin(a) * r);
    return SeaVarying(project(p), p, vec2f(away, a * radius), 0u, FOAM, vec3f(1.0), vec3f(0.0));
  }
  let lamps = arrayLength(&lampList);
  let boats = arrayLength(&boatList);
  if (i >= WALLS + lamps + boats) {
    // Four corners are enough; the others lie on the last two.
    return glowVertex(i - WALLS - lamps - boats, vec2f(min(step, 1.0), side) * 2.0 - 1.0);
  }
  if (i >= WALLS + lamps) { return wakeVertex(i - WALLS - lamps, step, side); }
  let lamp = lampList[i - WALLS];
  let foot = lamp.at.xz + frame.origin.xz;
  let distance = max(length(foot), 1.0);
  // Small lamps far away leave no streak that one could see.
  let sails = i - WALLS >= lamps - boats;
  if ((lamp.power < 1.0 && distance > 170.0) || (sails && distance > STREAK_SEEN)) { return NOWHERE; }
  let towards = foot / distance;
  // From under the camera to a little beyond the foot of the lamp, in steps that are even in the image.
  let t = min(step / f32(STREAK_STEPS), 1.0);
  let eye = -seaBelow(vec3f(0.0));
  let along = distance * 1.02 / (1.0 + (1.0 - t) * 14.0 * (1.0 - 0.5 * t)) + 0.5 * t;
  let toLamp = max(distance - along, 0.3);
  let bottom = vec3f(foot.x, seaBelow(vec3f(foot.x, 0.0, foot.y)), foot.y);
  // As far aside as facets are steep enough.
  let rise = eye / along + (lamp.at.y + frame.origin.y - bottom.y) / toLamp;
  let wide = min(2.4 * select(0.135, 0.075, lamp.within > 0.5) * rise / (1.0 / along + 1.0 / toLamp), 60.0) + 0.3;
  let q = towards * along + vec2f(-towards.y, towards.x) * wide * (side * 2.0 - 1.0);
  let p = vec3f(q.x, seaBelow(vec3f(q.x, 0.0, q.y)), q.y);
  var through = vec3f(1.0);
  if (sails) { through = airBefore(bottom).through; }
  return SeaVarying(project(p), p, vec2f(0.0), i - WALLS, STREAK, through, vec3f(0.0));
}

fn waveletsOf(q: vec2f, size: f32, phase: f32) -> vec2f {
  let t = frame.time / sqrt(size);
  let p = vec3f(q / size + vec2f(t * 0.35, t * 0.12), t * 0.55 + phase);
  let h = noise3(p);
  return vec2f(noise3(p + vec3f(0.12, 0.0, 0.0)) - h, noise3(p + vec3f(0.0, 0.12, 0.0)) - h) / 0.12;
}

/// Slopes of wavelets that are large enough to see one by one.
fn wavelets(q: vec2f, pixel: f32) -> vec2f {
  var slope = saturate(1.5 - pixel) * waveletsOf(q, 3.0, 0.0);
  if (pixel < 0.45) { slope += 1.4 * saturate(1.5 - 3.3 * pixel) * waveletsOf(q, 0.9, 19.0); }
  return slope;
}

/// Two ridges that spread from the bow, and foam where the screw turned the water over.
fn wakeLight(v: SeaVarying, view: vec3f, pixel: f32) -> vec4f {
  let behind = max(v.wall.x, 0.0);
  let aside = abs(v.wall.y);
  let place = v.p.xz - frame.origin.xz;
  let t = frame.time;
  // Each arm is a row of short crests, one behind the other. From afar they are one soft line.
  let near = saturate(1.5 - 1.4 * pixel);
  let crests = mix(0.5, noise3(vec3f(behind * 0.62 - aside * 0.9, aside * 0.35, t * 0.5)), near);
  let ruffled = noise3(vec3f(place * 0.45, t * 0.4)) - 0.5;
  let wide = 0.9 + 0.024 * behind;
  let shown = max(wide, 0.55 * pixel);
  let ridge = exp(-sq((aside - 1.0 - WAKE_SPREAD * behind + ruffled * wide) / shown)) * wide / shown *
    exp(-behind / 60.0) * smoothstep(-7.5, -3.0, v.wall.x) * smoothstep(0.25, 0.75, crests) * 1.5;
  let churned = 1.0 + 0.020 * behind;
  let blurred = max(churned, 0.5 * pixel);
  let lace = 0.6 * noise3(vec3f(place * 1.9, t * 0.5)) + 0.4 * noise3(vec3f(place * 5.0, t * 0.8));
  let fresh = exp(-behind / 30.0) * smoothstep(5.0, 8.0, v.wall.x);
  let foam = exp(-sq((aside + ruffled) / blurred)) * churned / blurred *
    mix(0.55, smoothstep(0.75 - 0.6 * fresh, 1.0 - 0.4 * fresh, lace), near) * sqrt(fresh);
  // The outer sides of the ridges mirror a higher, or a brighter part of the sky.
  let course = boatList[v.which];
  let out = vec2f(-course.y, course.x) * sign(v.wall.y) - course.xy * 0.4;
  let n = normalize(vec3f(out.x * 0.30, 1.0, out.y * 0.30));
  let mirror = environment(reflect(-view, n), 0.25) * (0.10 + 0.90 * pow(1.0 - saturate(dot(view, n)), 5.0));
  let white = vec3f(0.80, 0.84, 0.84) / PI * (lightFromAbove() + thingLight[2].rgb * max(scene.light.y, 0.0));
  let share = saturate(ridge * 0.6 + foam * 0.85);
  let light = mix(mirror + white * 0.16, white, saturate(foam / max(share, 1e-3)));
  return vec4f((light * v.through + v.light) * frame.exposure, 1.0) * share * smoothstep(WAKE_SEEN, WAKE_SEEN * 0.5, length(v.p));
}

@fragment
fn seaFragment(v: SeaVarying) -> @location(0) vec4f {
  if (v.kind == GLOW) {
    let light = v.light * frame.exposure * (exp(-dot(v.wall, v.wall) / 1.0) + 0.05 * exp(-dot(v.wall, v.wall) / 5.0)) / 3.4;
    return vec4f(light / (1.0 + max(light.r, max(light.g, light.b)) / 7.0), 0.0);
  }
  let distance = length(v.p);
  let view = -v.p / distance;
  let place = v.p.xz - frame.origin.xz;
  let pixel = distance * frame.pixelAngle / max(view.y, 0.03);
  if (v.kind == WAKE) { return wakeLight(v, view, pixel); }
  if (v.kind == FOAM) {
    let air = airNear(v.p, 2u);
    // The swell comes from the north-east and washes along the wall.
    let t = frame.time;
    let swell = 0.5 + 0.5 * sin(dot(place, vec2f(-0.21, 0.23)) + t * 0.9 + 2.0 * noise3(vec3f(place * 0.05, t * 0.1)));
    let reach = 0.35 + 2.4 * swell * swell + 1.6 * noise3(vec3f(place * 0.18, t * 0.13));
    let calm = select(1.0, 0.30, length(place) < 178.0);
    let density = calm * exp(-max(v.wall.x, 0.0) / reach) * smoothstep(6.6, 4.0, v.wall.x);
    // Bubbles gather in threads around cells of clear water, which the backwash pulls away from the wall.
    let drift = vec2f(v.wall.y - t * 0.10, v.wall.x * 1.5 - t * 0.22) + 0.7 * (vec2f(noise3(vec3f(place * 0.9, t * 0.2)), noise3(vec3f(place * 0.9 + 40.0, t * 0.2))) - 0.5);
    var lace = 0.0;
    for (var i = 0; i < 3; i++) {
      let size = select(select(0.21, 0.55, i == 1), 1.5, i == 0);
      let thread = 1.0 - abs(2.0 * noise3(vec3f(drift / size, t * 0.25 + f32(i) * 7.0)) - 1.0);
      lace += mix(0.5, sq(thread), saturate(1.6 - 3.0 * pixel / size)) * select(select(0.25, 0.35, i == 1), 0.40, i == 0);
    }
    let foam = 0.72 * smoothstep(0.95 - density * 0.95, 1.35 - density * 0.80, lace + 0.25 * density);
    let sun = thingLight[2].rgb;
    var light = vec3f(0.80, 0.84, 0.84) * (lightFromAbove() + sun * max(scene.light.y, 0.0)) / PI;
    light += LAMP * lampLevel() * scene.portLamps * 0.020;
    return vec4f((light * air.through + air.light) * frame.exposure, 1.0) * foam;
  }
  let lamp = lampList[v.which];
  let r = length(place);
  // The ring hides it from the open sea.
  if (lamp.within > 0.5 && r > 175.0) { return vec4f(0.0); }
  let to = lamp.at + frame.origin - v.p;
  let d = length(to);
  let l = to / d;
  let h = normalize(l + view);
  let slope = h.xz / max(h.y, 0.02);
  let total = roughness(r);
  if (dot(slope, slope) > 6.5 * total * total) { return vec4f(0.0); }
  let shown = saturate(1.6 - 3.0 * pixel / 3.4);
  // Near by, wavelets glint one by one, and only what is smaller than them blurs.
  let rest = total * mix(1.0, 0.42, shown);
  let fresnel = 0.02 + 0.98 * pow(1.0 - saturate(dot(view, h)), 5.0);
  let nv = max(view.y, 0.02);
  // Facets that would mirror it hide behind others at grazing angles.
  let hidden = 1.0 / (1.0 + 0.6 * total / nv);
  let light = lamp.tint * v.through * lampLevel() * lamp.power * scene.portLamps * fresnel * hidden / (4.0 * nv * sq(sq(h.y)) * d * d) *
    frame.exposure / (2.0 * PI * rest * rest);
  // Too faint, even where a facet mirrors it.
  if (light.r < 0.0015) { return vec4f(0.0); }
  let off = slope - wavelets(place, pixel) * total * 0.62;
  return vec4f(light * exp(-dot(off, off) / (2.0 * rest * rest)), 0.0);
}
