// The lounge as a few simple shapes, so that glass, brass and varnish mirror it where it really is.
// Positions relative to the middle of its floor.

const GLASS_TOP = 2.74;
fn glassRadius(y: f32) -> f32 { return 5.35 + 0.8656 * y - 0.1336 * y * y; }

const SECTOR = PI / 8.0;
/// Angle from the middle of the nearest pane.
fn withinSector(q: vec2f) -> f32 {
  let a = atan2(q.y, q.x) / SECTOR;
  return (a - round(a)) * SECTOR;
}

fn lantern(p: vec3f, d: vec3f, t: f32, rough: f32, blur: f32, at: vec3f) -> f32 {
  let along = dot(at - p, d);
  if (along < 0.0 || along > t + 0.2) { return 0.0; }
  let size = 0.14 + rough * along * 0.5;
  return 4.0 * smoothstep(size + blur, size - blur, length(p + d * along - at)) * sq(0.14 / size);
}

/// Radiance along a ray that begins inside the lounge.
fn roomAlong(p: vec3f, d: vec3f, rough: f32) -> vec3f {
  var t = 1e3;
  var kind = 0;
  let a = max(dot(d.xz, d.xz), 1e-6);
  let b = dot(p.xz, d.xz);
  // The panes lean, which two rounds settle.
  let away = dot(p.xz, p.xz);
  t = (-b + sqrt(max(b * b - a * (away - 6.1 * 6.1), 0.0))) / a;
  let radius = glassRadius(clamp(p.y + d.y * t, 0.0, GLASS_TOP));
  // What stands at the pane may be a little beyond it, by this measure.
  t = max((-b + sqrt(max(b * b - a * (away - radius * radius), 0.0))) / a, 0.0);
  let c = dot(p.xz, p.xz) - 1.45 * 1.45;
  let disc = b * b - a * c;
  // How far from the axis the ray passes, for the soft edge that the core has in rough surfaces.
  let aside = sqrt(max(away - b * b / a, 0.0));
  if (disc > 0.0 && b < 0.0 && c > 0.0) {
    let near = (-b - sqrt(disc)) / a;
    if (near < t) { t = near; kind = 1; }
  }
  let toFloor = select(1e3, -p.y / d.y, d.y < -1e-4);
  if (toFloor < t) { t = max(toFloor, 0.0); kind = 2; }
  let toCeiling = select(1e3, (2.50 - p.y) / d.y, d.y > 1e-4);
  if (toCeiling < t) { t = max(toCeiling, 0.0); kind = 3; }
  let q = p + d * t;
  let r = length(q.xz);
  let blur = 0.01 + rough * t * 0.6 + t * frame.pixelAngle;
  let sky = environment(d, max(rough, 0.05));
  let lamp = LAMP * lampLevel();
  let day = (lightFromAbove() + lightFromBelow()) * 0.03;
  var light = vec3f(0.0);
  let side = withinSector(q.xz) * r;
  if (kind == 0) {
    let post = smoothstep(-blur, blur, SECTOR * 0.5 * r - abs(side) - 0.03);
    light = mix(day * 0.2 + lamp * 0.02, sky, post);
    if (b < 0.0) { light *= 1.0 - 0.5 * smoothstep(1.45 + 1.2 * blur, 1.45, aside); }
  } else if (kind == 1) {
    let batten = 0.6 + 0.4 * smoothstep(0.7, -0.2, cos(atan2(q.z, q.x) * 192.0)) * saturate(1.0 - blur * 20.0);
    light = vec3f(0.36, 0.2, 0.1) * (lamp * (0.35 + 0.5 * exp(-q.y * 1.4)) + day * 2.0) * batten;
    light = mix(light, sky, smoothstep(1.45 - 1.2 * blur, 1.45, aside) * 0.5);
  } else if (kind == 2) {
    let window = smoothstep(-blur, blur, min(min(r - 3.55, 5.05 - r), 0.1257 * r - abs(side)));
    light = mix(vec3f(0.36, 0.2, 0.1) * (lamp * 0.5 * exp(-sq((r - 2.9) / 1.1)) + lamp * 0.05 + day * 2.0), sky, window);
  } else {
    let slats = r - 3.2;
    let stripe = mix(0.75, 0.45 + 0.6 * smoothstep(0.2, 0.6, abs(fract(atan2(q.z, q.x) / SECTOR * 16.0) - 0.5) * 2.0), saturate(1.0 - blur * 25.0));
    let wash = vec3f(0.4, 0.22, 0.11) * (lamp * (2.4 * exp(-max(slats, 0.0) * 2.6) + 0.12) + day) * stripe;
    let plate = vec3f(0.7, 0.66, 0.6) * (lamp * 0.10 + day);
    light = mix(plate, wash, smoothstep(-blur, blur, slats));
  }
  // Lanterns on the floor, as balls.
  light += lamp * (lantern(p, d, t, rough, blur, vec3f(2.90, 0.22, 0.72)) + lantern(p, d, t, rough, blur, vec3f(0.72, 0.22, -2.90)) +
    lantern(p, d, t, rough, blur, vec3f(1.10, 0.22, -1.91)) + lantern(p, d, t, rough, blur, vec3f(0.75, 0.22, 2.89)));
  return light;
}

/// How much sky and Earth there is around a place in the lounge, in the direction in which most of it can be seen.
fn windowLight(p: vec3f, n: vec3f, baked: vec4f) -> vec3f {
  let out = vec3f(p.x, 0.0, p.z) / max(length(p.xz), 0.1);
  let towards = normalize(out + n * 0.8 + 1e-3);
  let above = environment(normalize(vec3f(towards.x, 0.35, towards.z)), 0.55);
  let below = environment(normalize(vec3f(towards.x * 0.7, -0.8, towards.z * 0.7)), 0.55);
  return below * baked.y + above * baked.z;
}
