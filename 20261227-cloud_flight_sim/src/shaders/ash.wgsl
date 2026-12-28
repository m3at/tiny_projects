// Ash from the nearest volcano: a column that the wind bends over and carries off, dark by day and lit
// by the lava at night. A pass of its own, like that of the great storm, and never at the same time.
//
// Its axis is a streamline of the flow into a corner, the hyperbola u v = const, where u is metres
// downwind and v metres below the level at which the ash floats away.

@group(0) @binding(40) var surfaceDistance: texture_2d<f32>;
@group(0) @binding(41) var<storage, read> ambient: Ambient;
@group(0) @binding(42) var cloudColor: texture_2d<f32>;
@group(0) @binding(43) var cloudDistance: texture_2d<f32>;

// How much light it scatters rather than absorbs.
const ASH_ALBEDO = vec3f(0.32, 0.28, 0.25);

/// Where a point is in the plume.
struct AshPoint {
  // Metres along the axis from the crater, from the axis towards the outside of the bend, and sideways.
  at: vec3f,
  // Half its height and width there.
  size: vec2f,
  // Distance to its smooth envelope.
  d: f32,
}

struct AshSample {
  // Extinction (1/m).
  density: f32,
  // Distance that is certainly free of ash, or inside, in which it changes little.
  gap: f32,
  // Distance below the surface, inside.
  depth: f32,
  // How far the surface bulges here, about -0.5 to 0.5.
  relief: f32,
}

/// The two directions that belong to `AshPoint.at.xy`, as metres downwind and up, given u and v.
fn ashAxes(u: f32, v: f32) -> mat2x2f {
  let way = vec2f(max(u, 1.0), max(v, 0.0)) / length(vec2f(max(u, 1.0), max(v, 0.0)));
  return mat2x2f(way, vec2f(way.y, -way.x));
}

/// How sharply it bends: the harder it blows, the earlier the column gives in.
fn ashBend() -> f32 { return sq(500.0 + 75.0 * frame.windSpeed); }

/// u and v of a point `s` metres downwind of the crater at an altitude.
fn ashCorner(s: f32, altitude: f32) -> vec2f {
  return vec2f(s + ashBend() / ASH_RISE, lakeAltitude() + ASH_RISE + 0.04 * max(s, 0.0) - altitude);
}

fn ashPoint(p: vec3f) -> AshPoint {
  let o = p.xz - frame.volcano.xy;
  let wind = downwind();
  let corner = ashCorner(dot(o, wind), altitudeAt(p));
  let u = corner.x;
  let v = corner.y;
  let r = max(length(corner), 1.0);
  // Above that level there is only the way down to it.
  let outside = select(u * v / r, v, v < 0.0) - ashBend() / r;
  let along = (u * u - v * max(v, 0.0)) / r + ASH_RISE;
  let a = max(along, 0.0);
  let size = ashSize(a);
  let across = vec2f(outside + 0.025 * a * sin(ashWave(a) / 4096.0), dot(o, vec2f(-wind.y, wind.x)) - ashSway(a));
  // Distance to an ellipse, near enough.
  let inner = length(across / size);
  let d = inner * (inner - 1.0) / max(length(across / (size * size)), 1e-6);
  let deep = select(d, -min(size.x, size.y), inner < 0.05);
  return AshPoint(vec3f(a, across), size, max(deep, -along));
}

fn sampleAsh(point: AshPoint, footprint: f32) -> AshSample {
  let a = point.at.x;
  let height = point.size.x;
  let far = saturate(a / ASH_LENGTH);
  // The far end blurs into a veil. Cut out of the plume, shreds would look like blades from below.
  let veiled = smoothstep(0.3, 1.0, far);
  var d = point.d + height * 0.25 * veiled + max(a - ASH_LENGTH, 0.0);
  let big = 0.85 * height;
  let small = min(0.5 * height, 260.0);
  let detail = min(0.2 * height, 75.0);
  let reach = 0.55 * (big + small) + 0.55 * detail;
  if (d > reach) { return AshSample(0.0, (d - reach) * 0.8 + 20.0, 0.0, 0.0); }

  let c = point.at - vec3f(ashDrift(), 0.0, 0.0);
  let shape = textureSampleLevel(shapeTile, linearRepeat, c / 4096.0, log2(max(footprint / 6.0, 1.0)));
  let billow = shapeRelief(shape);
  d -= big * billow;
  if (d > 0.55 * (small + detail)) { return AshSample(0.0, (d - 0.55 * (small + detail)) * 0.6 + 12.0, 0.0, 0.0); }
  let lump = shapeRelief(textureSampleLevel(shapeTile, linearRepeat, (c.zxy + 140.0 * (shape.gag - 0.5)) / 1024.0, log2(max(footprint / 2.0, 1.0))));
  d -= small * lump;
  var relief = 0.5 * billow + 0.8 * lump;
  let softness = 12.0 + footprint + 0.03 * a + 1.1 * height * veiled;
  // Deep inside nobody sees it, and little of it is left where the surface is soft.
  let near = falloff(0.5 * softness, softness + detail, -d);
  if (footprint < 45.0 && near > 0.0) {
    let fine = textureSampleLevel(detailTile, linearRepeat, (c + 70.0 * (shape.agg - 0.5)) / 512.0, log2(max(max(footprint / 3.0, softness / 20.0), 1.0))).r - 0.45;
    d -= detail * fine * near;
    relief += 0.6 * fine * near;
    let close = falloff(1.5, 3.0, footprint) * falloff(10.0, 50.0, abs(d)) * falloff(40.0, 80.0, softness);
    if (close > 0.0) {
      let finest = close * (textureSampleLevel(detailTile, linearRepeat, c.zxy / 128.0, log2(max(footprint * 2.0, 1.0))).r - 0.45);
      d -= 18.0 * finest;
      relief += 0.4 * finest;
    }
  }
  let edge = smoothstep(0.0, 1.0, -d / softness);
  return AshSample(edge * ashExtinction(a), select(d * 0.6 + 12.0, 60.0 + 0.4 * softness, d < 0.0), max(-d, 0.0), relief);
}

/// Light that the ash at `p` sends to the camera.
fn ashSource(p: vec3f, point: AshPoint, ash: AshSample, footprint: f32, noise: f32, phase: f32) -> vec3f {
  let altitude = altitudeAt(p);
  let wind = downwind();
  let s = dot(p.xz - frame.volcano.xy, wind);
  let corner = ashCorner(s, altitude);
  let axes = ashAxes(corner.x, corner.y);
  let sigma = ashExtinction(point.at.x);

  // Through the smooth plume the way to the sun is a chord of an ellipse.
  let light = vec2f(dot(frame.light.xz, wind), frame.light.y);
  let toSun = vec2f(dot(axes[1], light), dot(frame.light.xz, vec2f(-wind.y, wind.x))) / point.size;
  let place = point.at.yz / point.size;
  let a = max(dot(toSun, toSun), 1e-9);
  let b = dot(place, toSun);
  let half = sqrt(max(b * b - a * (dot(place, place) - 1.0), 0.0));
  let chord = (max(half - b, 0.0) - max(-half - b, 0.0)) / a;
  var tau = 0.6 * sigma * min(chord, 4.0 * point.size.x);
  var start = 0.0;
  // Moonlight is too faint to show the second.
  for (var i = 0; i < select(2, 1, frame.night > 0.5); i++) {
    let stop = array(0.12, 0.5)[i] * point.size.x + 30.0;
    let at = p + frame.light * mix(start, stop, 0.3 + 0.4 * noise);
    tau += sampleAsh(ashPoint(at), footprint + 45.0).density * (stop - start);
    start = stop;
  }
  let sun = phase * exp(-tau) + 0.035 * exp(-0.3 * tau);

  let open = clamp(1.0 + 1.9 * ash.relief, 0.2, 2.0) / (1.0 + 0.004 * ash.depth);
  // Sky and sea are hidden by what lies above and below.
  let down = -axes[1].y * point.at.y / point.size.x;
  let sky = mix(ambient.ground, ambient.sky, clamp(0.5 - 0.6 * down, 0.0, 1.0));

  let toLake = vec3f(frame.volcano.x, lakeAltitude() - altitudeAt(vec3f(0.0)), frame.volcano.y) - p;
  let r2 = dot(toLake, toLake);
  // From the lake, and from the flows on the slopes, both upwards.
  let glow = moltenLight() * vec3f(1.4, 0.77, 0.56) * exp(-0.01 * ash.depth) * clamp(1.0 + 1.6 * ash.relief, 0.15, 2.0) *
    (sq(150.0) / (r2 + sq(120.0)) * exp(-sqrt(r2) / 2200.0) + 0.006 / (1.0 + r2 / sq(3000.0)) * clamp(0.5 + down, 0.0, 1.5));
  return ASH_ALBEDO * (directLight(altitude) * sun * mix(1.0, open, 0.6) + 0.7 * sky * open + glow);
}

/// Between which distances a ray is in the wedge around the plume, in any wind up to 15 m/s.
fn ashSpan(dir: vec3f) -> vec2f {
  let wind = downwind();
  let across = vec2f(-wind.y, wind.x);
  let o = -frame.volcano.xy;
  // Metres downwind of the crater, above the lake and sideways.
  let start = vec3f(dot(o, wind), frame.altitude - lakeAltitude(), dot(o, across));
  let way = vec3f(dot(dir.xz, wind), dir.y, dot(dir.xz, across));
  // How far inside its walls: the near end, the floor and one side, and then those opposite. The planet curves
  // away below the floor, by less than 400 m where it can be seen.
  let low = mat3x3f(1.0, -0.145, 0.23, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
  let high = mat3x3f(-1.0, 0.1, 0.23, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0);
  let lowSlope = low * way;
  let highSlope = high * way;
  let lowAt = -(low * start + vec3f(1500.0, 800.0, 2000.0)) / lowSlope;
  let highAt = -(high * start + vec3f(ASH_LENGTH + 2000.0, 4700.0, 2000.0)) / highSlope;
  // A ray enters through the walls towards which it has more and more room.
  let near = max(select(vec3f(0.0), lowAt, lowSlope > vec3f(0.0)), select(vec3f(0.0), highAt, highSlope > vec3f(0.0)));
  let far = min(select(vec3f(1e9), lowAt, lowSlope < vec3f(0.0)), select(vec3f(1e9), highAt, highSlope < vec3f(0.0)));
  return vec2f(max(near.x, max(near.y, near.z)), min(far.x, min(far.y, far.z)));
}

@fragment
fn marchAsh(in: FullscreenVarying) -> CloudLayer {
  let texel = vec2i(in.position.xy);
  let others = textureLoad(cloudColor, texel, 0);
  let othersAt = textureLoad(cloudDistance, texel, 0).r;
  let uv = in.uv + frame.cloudJitter / frame.cloudSize;
  let dir = viewRay(uv);
  let span = ashSpan(dir);
  let surface = textureLoad(surfaceDistance, vec2u(clamp(uv, vec2f(0.0), vec2f(0.9999)) * frame.size), 0).r;
  var end = min(span.y, surface);
  if (others.a < 0.01) { end = min(end, othersAt); }
  var t = span.x;

  let noise = dither(in.position.xy - 0.5, frame.index);
  let mu = dot(dir, frame.light);
  let phase = mix(henyeyGreenstein(mu, 0.65), henyeyGreenstein(mu, -0.2), 0.45);
  var through = 1.0;
  var light = vec3f(0.0);
  var distance = 0.0;
  var weight = 0.0;
  var first = true;
  var lit = vec3f(0.0);
  var refresh = true;
  var i = 0;
  while (through > 0.1) {
    // As in `marchClouds`, neighbours look for their next samples together, and then shade them.
    var p: vec3f;
    var footprint: f32;
    var point: AshPoint;
    var ash: AshSample;
    for (; i < 90 && t < end; i++) {
      p = dir * t;
      footprint = t * frame.pixelAngle;
      point = ashPoint(p);
      ash = sampleAsh(point, footprint);
      if (ash.density > 0.0) { break; }
      t += ash.gap * max(1.0, f32(i) / 14.0) + footprint * 7.0;
      first = true;
    }
    if (i >= 90 || t >= end) { break; }
    i++;
    // Thin where the ash is thick.
    var stride = min((20.0 + footprint * 3.5 + 0.45 / ash.density) * (2.5 - 1.5 * through), ash.gap + 8.0 * footprint);
    if (first) {
      stride *= select(0.3 + noise, 0.8, t == 0.0);
      first = false;
      refresh = true;
    }
    stride = min(stride, end - t + 1.0);
    // Two samples share their light.
    if (refresh) { lit = ashSource(p, point, ash, footprint, fract(noise + 0.618 * f32(i)), phase); }
    refresh = !refresh;
    let stepThrough = exp(-ash.density * stride);
    let absorbed = through * (1.0 - stepThrough);
    light += absorbed * lit;
    distance += absorbed * t;
    weight += absorbed;
    through *= stepThrough;
    t += stride;
  }
  if (weight <= 0.0) { return CloudLayer(others, vec4f(othersAt)); }
  distance /= weight;
  if (through <= 0.1) {
    light /= 1.0 - through;
    through = 0.0;
  }
  let haze = aerialPerspective(uv, distance);
  let ash = vec4f(light * haze.a + haze.rgb * (1.0 - through), through);
  return layClouds(ash, distance, others, othersAt);
}
