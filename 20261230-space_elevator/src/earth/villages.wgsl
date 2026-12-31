// Lamps on the islands around the anchor by night, see villages.ts. Lengths in kilometres, places relative to the camera.

const VILLAGES_MOST = 24;
const VILLAGE_LAMPS = 16;

struct Villages {
  // The middle of each, and a number of its own.
  places: array<vec4f, VILLAGES_MOST>,
  // Illuminance at 1 km, dimmed by haze, and how much brighter than that its lighthouse flashes now.
  lights: array<vec4f, VILLAGES_MOST>,
  // Of the camera above the sea.
  height: f32,
  count: u32,
}

var<uniform> villages: Villages;

/// A point of light and its streak on the water, spread over a pixel or the size of the lamp. `o` is how far beside and
/// above it a ray passes, in radians, `reach` how far down the streak goes, and `calm` how strong it is.
fn lampAt(o: vec2f, width: f32, reach: f32, calm: f32) -> f32 {
  let point = exp(-0.5 * dot(o, o) / sq(width)) / (2.0 * PI * sq(width));
  if (o.y > 0.0) { return point; }
  return point + calm * exp(-0.5 * sq(o.x / width) + o.y / reach) / (2.5 * width * reach) * smoothstep(0.0, -width, o.y);
}

fn villageLights(dir: vec3f, clouds: Clouds) -> vec3f {
  var light = vec3f(0.0);
  if (frame.panorama > 0.5) { return light; }
  let pixel = length(frame.up) * 2.0 / frame.size.y;
  // From higher up, what the water mirrors is not on this side of the lamps.
  let calm = 0.3 * falloff(0.3, 3.0, villages.height);
  for (var i = 0u; i < villages.count; i++) {
    let place = villages.places[i];
    let ahead = dot(place.xyz, dir);
    let beside = place.xyz - dir * ahead;
    // Few pixels are close to any.
    if (ahead <= 0.0 || dot(beside, beside) > sq(0.8 + 14.0 * pixel * ahead)) { continue; }
    let received = villages.lights[i];
    let open = select(clouds.through, 1.0, clouds.distance > ahead);
    // In a row, in a direction that is up to chance: the map does not tell which way an island runs.
    let turn = 6.28 * hash21(vec2f(place.w, 3.0));
    let along = vec3f(cos(turn), 0.0, sin(turn));
    let right = normalize(vec3f(-dir.z, 0.0, dir.x) + vec3f(1e-5, 0.0, 0.0));
    let up = cross(right, dir);
    for (var k = 0; k < VILLAGE_LAMPS; k++) {
      let a = hash21(vec2f(place.w * 7.0 + 1.0, f32(k)));
      let b = hash21(vec2f(place.w * 5.0 + 2.0, f32(k) + 40.0));
      let at = place.xyz + along * (a - 0.5) * 1.4 + vec3f(-along.z, 0.0, along.x) * (b - 0.5) * 0.3;
      let distance = length(at);
      let o = vec2f(dot(dir * distance - at, right), dot(dir * distance - at, up)) / distance;
      let width = max(0.6 * pixel, 0.004 / distance);
      let reach = 1.2 * pixel + 0.8 * villages.height / sq(max(distance, 1.0));
      // Warm in the lanes, and cool on the quay.
      let quay = k < 2;
      let tint = select(vec3f(1.35, 0.76, 0.27), vec3f(0.85, 1.0, 1.1), quay);
      let own = hash21(vec2f(place.w * 3.0 + 5.0, f32(k) + 80.0));
      let share = select(0.015 + 0.16 * own * own * own, 0.09, quay);
      light += open * received.rgb * share * tint * lampAt(o, width, reach, calm) / sq(distance);
    }
    if (received.a > 0.001) {
      let distance = length(place.xyz);
      let o = vec2f(dot(dir * distance - place.xyz, right), dot(dir * distance - place.xyz, up)) / distance;
      light += open * received.rgb * received.a * lampAt(o - vec2f(0.0, 0.03 / distance), 0.9 * pixel, 4.0 * pixel, calm) / sq(distance);
    }
  }
  return light;
}
