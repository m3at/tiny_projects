// Rain and hail close to the camera: streaks on nested tubes around the way that the drops come.

fn hashDrop(p: vec2f) -> vec3f {
  let q = fract(vec3f(p.xyx) * vec3f(0.1031, 0.103, 0.0973));
  let r = q + dot(q, q.yzx + 33.33);
  return fract((r.xxy + r.yzz) * r.zyx);
}

/// Radiance of the drops in a direction, dimmed by their opacity in a.
fn downpour(dir: vec3f) -> vec4f {
  let speed = length(phenomena.fall);
  let source = -phenomena.fall / speed;
  let side = normalize(cross(source, select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(source.y) > 0.8)));
  let across = max(length(dir - source * dot(dir, source)), 1e-3);
  let turn = atan2(dot(dir, cross(source, side)), dot(dir, side)) / (2.0 * PI) + 0.5;
  // What one of them covers while a picture is taken.
  let streak = max(speed / 60.0, 0.12);
  let gap = streak * 5.0;

  var opacity = 0.0;
  var radius = 1.6;
  for (var tube = 0; tube < 4; tube++) {
    let columns = floor(radius * 50.0);
    let column = floor(turn * columns);
    let seed = hashDrop(vec2f(column, f32(tube) * 17.0 + 3.0));
    let along = (radius * dot(dir, source) / across + phenomena.fallen) / gap + seed.x * 97.0;
    let drop = hashDrop(vec2f(floor(along) % 1024.0, column + f32(tube) * 531.0));
    let hail = drop.z < phenomena.hail * 0.3;
    if (drop.y < max(phenomena.rain, 0.6 * phenomena.hail)) {
      let away = radius / across;
      let blur = away * frame.pixelAngle * 0.8;
      let half = select(0.0022, 0.007, hail);
      let width = max(half, blur);
      let aside = (fract(turn * columns) - 0.2 - 0.6 * seed.z) * 2.0 * PI * radius / columns;
      let length = select(streak, streak * 0.7, hail);
      let at = (fract(along) - 0.1 - 0.5 * drop.x) * gap;
      // Pixels near the axis cover many drops.
      let many = saturate(away * frame.pixelAngle / across / gap);
      let within = mix(smoothstep(0.0, 0.25, at / length) * falloff(0.75, 1.0, at / length), 0.2, many);
      opacity += select(0.3, 0.75, hail) * min(half / width, 1.0) * exp(-sq(aside / width)) * within;
    }
    radius *= 2.1;
  }
  opacity = min(opacity, 0.8);
  let light = 1.3 * mix(luminance(ambient.sky), luminance(ambient.ground), 0.4) * vec3f(0.92, 1.02, 1.0) + LIGHTNING_COLOR * stormGlow(vec3f(0.0)) * 0.5;
  return vec4f(light * opacity, opacity);
}
