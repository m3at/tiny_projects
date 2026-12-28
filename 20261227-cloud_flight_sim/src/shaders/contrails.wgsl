// White lines in the sky: condensation trails of the engines, and the cores of the vortices that
// wingtips and propeller blades shed. Each strand is a ribbon that always faces the camera.

@group(0) @binding(40) var surfaceDistance: texture_2d<f32>;
@group(0) @binding(62) var resolvedDistance: texture_2d<f32>;

// Strands along the path come from the wingtips, then the engines. The propeller's blades follow.
const WINGTIPS = 2u;
const PATH_STRANDS = 4u;
// From the middle of either aircraft to its wingtips, in metres.
const TIP = 5.1;
const TIP_HEIGHT = vec2f(0.46, -0.03);

struct ContrailVarying {
  @builtin(position) position: vec4f,
  @location(0) world: vec3f,
  // -1 to 1 across the ribbon.
  @location(1) across: f32,
  @location(2) radius: f32,
  @location(3) age: f32,
  // Metres flown up to here, and how far that is behind the aircraft.
  @location(4) along: vec2f,
  // Optical depth through the middle.
  @location(5) depth: f32,
  @location(6) daylight: vec3f,
  // Unit vector across the ribbon.
  @location(7) side: vec3f,
  @location(8) @interpolate(flat) strand: u32,
}

/// The middle of a ribbon at one point along it.
struct Strand {
  position: vec3f,
  aft: vec3f,
  radius: f32,
  depth: f32,
  age: f32,
  along: vec2f,
}

/// Where the air that the aircraft met at a point has got to.
fn drifted(i: i32) -> vec3f {
  let point = trail[clamp(i, 0, i32(TRAIL_POINTS) - 1)];
  return point.position + vec3f(frame.wind.x, 0.0, frame.wind.y) * point.age;
}

fn direction(a: vec3f, b: vec3f) -> vec3f { return (b - a) / max(distance(a, b), 1e-3); }

/// How close a point is to condensing by itself, from 0 to 1 within `reach` metres of a cloud.
fn moistness(p: vec3f, reach: f32) -> f32 {
  let field = sampleClip(toCloudSpace(p), clipLevel(p, 0.0));
  return falloff(0.0, reach, max(field.r, -field.a));
}

fn propellerStrand(piece: u32, blade: u32) -> Strand {
  let along = min(f32(piece) * 0.16, 11.0);
  let airframe = aircraft.parts[0];
  let turn = 2.0 * PI * (f32(blade) / 3.0 - along / 6.0) - aircraft.spin;
  let position = airframe * vec4f(1.08 * cos(turn), 1.08 * sin(turn), along - 3.8, 1.0);
  let aft = airframe * vec4f(1.13 * sin(turn), -1.13 * cos(turn), 1.0, 0.0);
  let depth = 0.6 * sq(1.0 - along / 11.0) * max(moistness(position.xyz, 160.0), falloff(20.0, 80.0, altitudeAt(position.xyz)));
  return Strand(position.xyz, normalize(aft.xyz), 0.025 + 0.007 * along, depth, 0.0, vec2f(along, 1e3));
}

fn pathStrand(piece: u32, strand: u32) -> Strand {
  let i = min(piece / TRAIL_PIECES, TRAIL_POINTS - 2u);
  let f = f32(piece - i * TRAIL_PIECES) / f32(TRAIL_PIECES);
  let a = trail[i];
  let b = trail[i + 1u];
  let near = drifted(i32(i));
  let far = drifted(i32(i) + 1);
  let reach = distance(near, far);
  let leaving = direction(drifted(i32(i) - 1), far) * reach;
  let arriving = direction(near, drifted(i32(i) + 2)) * reach;
  let f2 = f * f;
  let f3 = f2 * f;
  var p = near * (2.0 * f3 - 3.0 * f2 + 1.0) + leaving * (f3 - 2.0 * f2 + f)
    + far * (3.0 * f2 - 2.0 * f3) + arriving * (f3 - f2);
  let aft = normalize(mix(leaving, arriving, f) + (far - near) + vec3f(0.0, 1e-4, 0.0));
  let right = normalize(mix(a.right, b.right, f));
  let up = cross(right, -aft);

  let age = mix(a.age, b.age, f);
  let along = mix(a.travelled, b.travelled, f);
  let load = mix(a.load, b.load, f);
  let jet = mix(a.jet, b.jet, f);
  let hand = select(-1.0, 1.0, (strand & 1u) == 1u);
  let sway = vec2f(sin(along / 13.0 + hand) + sin(along / 31.0), sin(along / 17.0) + sin(along / 29.0 + hand));
  var radius: f32;
  var depth: f32;
  if (strand < WINGTIPS) {
    // Moist air near clouds condenses at a mere tug on the stick.
    let moist = moistness(p, 350.0);
    let pull = smoothstep(2.6 - 1.3 * moist, 5.5 - 2.5 * moist, load * mix(1.7, 1.0, jet));
    p += right * hand * TIP + up * mix(TIP_HEIGHT.x, TIP_HEIGHT.y, jet) + (right * hand * sway.x + up * sway.y) * 0.11 * min(age, 12.0) - up * age * 0.8;
    radius = 0.06 + 0.07 * age;
    depth = 1.0 * pull * exp(-age / 14.0);
  } else {
    p += right * hand * (0.8 + 4.0 * (1.0 - exp(-0.25 * age))) + (right * sway.x + up * sway.y) * 0.16 * min(age, 20.0) - up * age * 0.5;
    radius = 0.5 + 1.2 * sqrt(age) + 0.35 * age;
    depth = 1.6 * jet * exp(-age / 24.0) * smoothstep(150.0, 700.0, altitudeAt(p)) * smoothstep(0.1, 0.5, age);
  }
  depth *= falloff(f32(TRAIL_POINTS) * 0.75, f32(TRAIL_POINTS) - 2.0, f32(i) + f);

  return Strand(p, aft, radius, depth, age, vec2f(along, trail[0].travelled - along));
}

@vertex
fn contrailVertex(@builtin(vertex_index) vertex: u32, @builtin(instance_index) strand: u32) -> ContrailVarying {
  let piece = vertex / 2u;
  var s: Strand;
  if (strand >= PATH_STRANDS) {
    s = propellerStrand(piece, strand - PATH_STRANDS);
  } else {
    s = pathStrand(piece, strand);
  }
  // Thinner than a pixel, it turns fainter instead.
  let radius = max(s.radius, length(s.position) * frame.pixelAngle * 1.4);
  // Within a cloud there is nothing to tell it from.
  let murk = saturate(2.0 * sampleClip(toCloudSpace(s.position), clipLevel(s.position, 0.0)).g);
  // Right in front of the lens it would look solid.
  let clear = smoothstep(3.0, 14.0, length(s.position));
  let depth = s.depth * s.radius / radius * (1.0 - murk) * clear;
  let side = normalize(cross(s.aft, s.position) + vec3f(1e-5));
  let across = select(-1.0, 1.0, (vertex & 1u) == 1u);
  let world = s.position + side * across * radius;
  let daylight = directLight(altitudeAt(s.position)) * cloudShadow(s.position);

  return ContrailVarying(project(world), world, across, radius, s.age, s.along, depth, daylight, side, strand);
}

/// Level of the noise that matches the size of a pixel, for noise that repeats after `period` metres.
fn mip(range: f32, period: f32) -> f32 { return log2(max(range * frame.pixelAngle * 128.0 / period, 1.0)); }

@fragment
fn contrailFragment(in: ContrailVarying) -> @location(0) vec4f {
  let uv = in.position.xy / aircraft.output;
  let range = length(in.world);
  let view = in.world / range;
  let u = in.across;

  // Engine trails billow; vortices are wound from strands.
  var density = sq(1.0 - u * u);
  if (in.strand < WINGTIPS || in.strand >= PATH_STRANDS) {
    let twist = cos(in.along.x * 0.9 + 2.0 * asin(clamp(u, -1.0, 1.0)));
    let wisps = textureSampleLevel(detailTile, linearRepeat, vec3f(in.along.x / 60.0, u * 0.1, 0.3), 0.0).g;
    density *= (1.0 + 0.4 * twist * falloff(60.0, 300.0, range)) * mix(1.0, smoothstep(0.35, 0.85, wisps) * 1.5, saturate(in.age / 8.0));
    density *= smoothstep(0.0, 1.2, in.along.y - select(0.4, 3.2, aircraft.jet == 1u));
  } else {
    let at = vec3f(in.along.x, u * in.radius, f32(in.strand) * 40.0);
    let broad = textureSampleLevel(detailTile, linearRepeat, at.xzy / 211.0, mip(range, 211.0)).r;
    let puffs = textureSampleLevel(detailTile, linearRepeat, at / 83.0, mip(range, 83.0)).r;
    let fine = textureSampleLevel(detailTile, linearRepeat, at.yxz / 19.0, mip(range, 19.0)).r;
    let ragged = 1.0 - abs(u) + 2.6 * (0.25 * broad + 0.4 * puffs + 0.35 * fine - 0.6);
    density = smoothstep(0.0, 1.0, ragged) * (1.0 - u * u);
  }
  let opacity = 1.0 - exp(-in.depth * density);

  // Hidden by whatever is nearer, for clouds in proportion to how much of them is in front.
  let clouds = textureSampleLevel(resolvedClouds, linearClamp, uv, 0.0);
  let texel = vec2u(uv * frame.size);
  let cloudAt = textureLoad(resolvedDistance, texel, 0).r;
  let hidden = smoothstep(0.93, 1.07, range / cloudAt);
  let ground = textureLoad(surfaceDistance, texel, 0).r;
  let seen = mix(1.0, clouds.a, hidden) * step(range, ground);

  let mu = dot(view, frame.light);
  let phase = mix(henyeyGreenstein(mu, 0.75), henyeyGreenstein(mu, -0.1), 0.5);
  // The far side of a dense trail is in its own shade.
  let normal = in.side * u - view * sqrt(max(1.0 - u * u, 0.0));
  let shade = mix(1.0, 0.45 + 0.55 * smoothstep(-0.7, 0.8, dot(normal, frame.light)), opacity);
  let light = in.daylight * (phase * 0.9 + 0.17) * shade + ambient.sky * 1.1;
  let haze = aerialPerspective(uv, range);
  return vec4f(light * haze.a + haze.rgb, 1.0) * opacity * seen;
}
