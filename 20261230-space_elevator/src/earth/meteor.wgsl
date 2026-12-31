// A shooting star, see meteors.ts. Lengths in kilometres, places relative to the camera.

struct Meteor {
  begin: vec3f,
  // Of its head. 0 if there is none.
  radiance: f32,
  end: vec3f,
  // Seconds since it began, and how long it burns.
  age: f32,
  lasts: f32,
}

var<uniform> meteor: Meteor;

/// How long a train glows, in seconds.
const TRAIN = 0.3;

/// How brightly it burns along its way, with a flare towards the end.
fn burning(along: f32) -> f32 {
  return smoothstep(0.0, 0.35, along) * (0.45 + exp(-sq((along - 0.8) / 0.08))) * smoothstep(1.0, 0.95, along);
}

fn meteorLight(dir: vec3f, path: Path) -> vec3f {
  if (meteor.radiance == 0.0 || frame.panorama > 0.5) { return vec3f(0.0); }
  // Where the way that it has gone comes closest to the ray.
  let way = meteor.end - meteor.begin;
  let gone = saturate(meteor.age / meteor.lasts);
  let slant = dot(way, dir);
  let u = clamp((dot(meteor.begin, dir) * slant - dot(meteor.begin, way)) / max(dot(way, way) - slant * slant, 1e-3), 0.0, gone);
  let p = meteor.begin + way * u;
  let distance = dot(p, dir);
  if (distance <= 0.0 || (path.hits && distance > path.end)) { return vec3f(0.0); }
  // Wide enough to fill pixels, or the average over time would take it for noise.
  let pixel = length(frame.up) * 2.0 / frame.size.y;
  let away = length(p - dir * distance) / distance / pixel;
  let since = meteor.age - u * meteor.lasts;
  // The train is thin, and thinner the older it is.
  let train = 0.09 * exp(-since / TRAIN) * burning(u) * smoothstep(mix(1.4, 0.8, saturate(since / TRAIN)), 0.2, away);
  let ahead = length(meteor.begin + way * gone - dir * dot(meteor.begin + way * gone, dir)) / distance / pixel;
  let head = burning(gone) * smoothstep(2.6, 1.3, ahead);
  // Oxygen and magnesium glow green, and what is left of it cools to a dull orange.
  let cooled = mix(vec3f(0.5, 1.0, 0.68), vec3f(1.0, 0.62, 0.4), smoothstep(0.1, 0.7, since));
  return meteor.radiance * (head * vec3f(0.72, 1.0, 0.86) + train * cooled);
}
