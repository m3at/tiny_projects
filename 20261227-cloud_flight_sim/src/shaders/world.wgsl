// Everything that stands, floats or flies in the world, drawn over the finished scene together with the
// aircraft. The substances are generated from world-mesh.ts.

@group(0) @binding(40) var surfaceDistance: texture_2d<f32>;
@group(0) @binding(41) var<storage, read> ambient: Ambient;
@group(0) @binding(65) var scene: texture_2d<f32>;
@group(0) @binding(61) var resolvedClouds: texture_2d<f32>;
@group(0) @binding(62) var resolvedDistance: texture_2d<f32>;

struct WorldVertex {
  @location(0) position: vec3f,
  // Normal, and flex or radius.
  @location(1) normal: vec4f,
  // Texture coordinates, occlusion and substance.
  @location(2) surface: vec4f,
  // As in `Instance`.
  @location(3) at: vec4f,
  @location(4) turn: vec4f,
  @location(5) tint: vec4f,
  @location(6) accent: vec4f,
  @location(7) shade: f32,
  @location(8) phase: f32,
}

struct WorldVarying {
  @builtin(position) position: vec4f,
  // Relative to the camera.
  @location(0) world: vec3f,
  @location(1) normal: vec3f,
  @location(2) body: vec3f,
  @location(3) facing: vec3f,
  // Texture coordinates, occlusion, and the share of a pixel that something thin covers.
  @location(4) surface: vec4f,
  // As in `Instance`.
  @location(5) @interpolate(flat) shade: f32,
  @location(6) @interpolate(flat) substance: u32,
  @location(7) @interpolate(flat) tint: vec4f,
  @location(8) @interpolate(flat) accent: vec4f,
}

fn rotate(q: vec4f, v: vec3f) -> vec3f { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }

/// Where a vertex is in the world, moved by the wind, and thickened to be seen from afar.
/// The last component is the share of the thickened width that is really there.
fn placed(in: WorldVertex, substance: u32) -> vec4f {
  var p = rotate(in.turn, in.position) * in.at.w + in.at.xyz;
  if (substance == BARK || substance == RIG) {
    let radius = in.normal.w * in.at.w;
    // Wide enough to always meet one of the four samples of a pixel.
    let least = 0.18 * frame.pixelAngle * length(in.at.xyz);
    if (radius > 0.0 && radius < least) {
      p += rotate(in.turn, in.normal.xyz) * (least - radius);
      return vec4f(p, radius / least);
    }
  } else if (substance == SAIL && in.phase < 0.0) {
    // Filled from the other side.
    return vec4f(rotate(in.turn, in.position * vec3f(-1.0, 1.0, 1.0)) * in.at.w + in.at.xyz, 1.0);
  } else if (substance == FEATHER) {
    // `phase` holds a phase in [0, 2 pi) and sixteen steps of amplitude. The hand follows the arm.
    let amplitude = floor(in.phase / 8.0) / 15.0;
    let cycle = in.phase % 8.0;
    let side = sign(in.position.x);
    let arm = min(abs(in.position.x), 0.3);
    let hand = abs(in.position.x) - arm;
    let a = 0.12 + amplitude * 0.85 * sin(cycle);
    let b = a - 0.22 + amplitude * 0.9 * sin(cycle - 1.3);
    let body = vec3f(side * (arm * cos(a) + hand * cos(b)), in.position.y + arm * sin(a) + hand * sin(b), in.position.z);
    // Far away, as large as can still be seen, but fainter.
    let least = max(1.1 * frame.pixelAngle * length(in.at.xyz), in.at.w);
    return vec4f(rotate(in.turn, body) * least + in.at.xyz, in.at.w / least);
  } else if (substance == HIDE) {
    // The tail bends down, as the back does in a dive.
    let body = in.position - vec3f(0.0, in.phase * in.normal.w * in.normal.w * 2.0, 0.0);
    return vec4f(rotate(in.turn, body) * in.at.w + in.at.xyz, 1.0);
  } else if (substance == FROND || substance == LEAF) {
    let t = frame.time * 1.7 + in.phase + in.position.x;
    let gust = (0.03 * frame.windSpeed + 0.9 * tempestWind(in.at.xyz)) * in.normal.w;
    p += vec3f(1.0, 0.0, 0.35) * gust * (0.6 + 0.4 * sin(t)) + vec3f(0.0, 0.5 * gust * sin(t * 1.31 + in.position.z), 0.0);
  }
  return vec4f(p, 1.0);
}

@vertex
fn worldVertex(in: WorldVertex) -> WorldVarying {
  let substance = u32(in.surface.w * 255.0 + 0.5);
  let p = placed(in, substance);
  return WorldVarying(project(p.xyz), p.xyz, rotate(in.turn, in.normal.xyz), in.position, in.normal.xyz, vec4f(in.surface.xyz, p.w), in.shade, substance,
    vec4f(in.tint.rgb * in.tint.rgb, in.tint.a), vec4f(in.accent.rgb * in.accent.rgb, in.accent.a));
}

fn screenUv(p: vec3f) -> vec2f {
  let clip = project(p);
  return clamp(vec2f(clip.x, -clip.y) / clip.w * 0.5 + 0.5, vec2f(0.0), vec2f(1.0));
}

/// Distance to the land or water behind a pixel. Its inverse is what varies linearly over a plane.
fn groundBehind(uv: vec2f) -> f32 {
  // The texture was rendered through a jittered camera.
  let q = uv * frame.size - frame.jitter - 0.5;
  let f = fract(q);
  let near = 1.0 / textureGather(0, surfaceDistance, linearClamp, (floor(q) + 1.0) / frame.size);
  return 1.0 / mix(mix(near.w, near.z, f.x), mix(near.x, near.y, f.x), f.y);
}

/// The light and transmittance of the clouds that are nearer than `range`.
fn cloudsBefore(uv: vec2f, range: f32) -> vec4f {
  let texel = min(vec2u(uv * frame.size), vec2u(frame.size) - 1u);
  let hidden = smoothstep(0.93, 1.07, range / textureLoad(resolvedDistance, texel, 0).r);
  return mix(vec4f(0.0, 0.0, 0.0, 1.0), textureLoad(resolvedClouds, texel, 0), hidden);
}

/// Whether something at `range` lies on the land or water behind its pixel, rather than behind that.
fn liesOn(ground: f32, range: f32) -> f32 { return falloff(1.0, 3.0, abs(ground - range) / (2.0 + 0.02 * range)); }

const LAMPLIGHT = vec3f(1.0, 0.56, 0.22);

/// Whether people have lit their lamps, some earlier than others, for the night or for the great storm.
fn dusk(p: vec3f, random: f32) -> f32 {
  let lit = falloff(-0.05, 0.02, frame.sun.y * (1.0 - 1.3 * tempestGloom(p)) + 0.07 * (random - 0.5));
  // By day they have to stand up to eyes that are used to more light.
  return lit * (1.0 + 5.0 * smoothstep(0.0, 0.25, frame.sun.y));
}

/// 1 within `half` of zero, with edges as wide as a pixel.
fn stripe(x: f32, half: f32, pixel: f32) -> f32 { return falloff(half - pixel, half + pixel, abs(x)); }

struct Covered {
  @location(0) color: vec4f,
  @builtin(sample_mask) samples: u32,
}

/// As many of the four samples of a pixel as `coverage` asks for. Alpha to coverage would dither them in a
/// visible pattern. `random` chooses which come first, so that things behind one another hide more.
/// Only samples among `own` are filled.
fn covered(color: vec3f, coverage: f32, random: f32, own: u32) -> Covered {
  let run = (1u << u32(saturate(coverage) * 4.0 + 0.5)) - 1u;
  let turned = run << u32(random * 3.99);
  return Covered(vec4f(color, 1.0), (turned | (turned >> 4u)) & own);
}

@fragment
fn worldFragment(in: WorldVarying, @builtin(front_facing) front: bool) -> Covered {
  let range = length(in.world);
  let dir = in.world / range;
  let footprint = range * frame.pixelAngle;
  let uv = screenUv(in.world);
  // What the lens is about to run into dissolves.
  let slender = in.substance == BARK || in.substance == RIG;
  var coverage = select(in.surface.w, 1.0, slender) * smoothstep(2.0, 9.0, range) * smoothstep(-0.5, 0.5, (groundBehind(uv) * 1.0005 - range) / (0.5 + 0.002 * range) + 0.5);
  var normal = normalize(in.normal);
  var facing = normalize(in.facing);
  if (dot(normal, dir) > 0.0) { normal = -normal; facing = -facing; }
  let substance = in.substance;
  // Derivatives have to come before branching on anything that varies.
  let pixel = fwidth(in.body);
  let along = in.surface.x * 26.0 + abs(in.surface.y - 0.5) * 7.0;
  let blur = falloff(0.25, 0.9, fwidth(along));
  let face = normalize(cross(dpdx(in.world), dpdy(in.world)));
  // The far side of a crown is hidden by the near one, and half of a wood by the ground.
  if (coverage < 0.125 || (substance == LEAF && !front)) { return Covered(vec4f(0.0), 0u); }

  var albedo = in.tint.rgb;
  // Light that shines through, and the gloss of wet or painted things.
  var through = 0.0;
  var gloss = 0.0;
  var glow = vec3f(0.0);
  let occlusion = in.surface.z;
  if (substance == FROND) {
    // Leaflets, which blur into an even veil further away.
    let gap = abs(fract(along) - 0.5) * 2.0;
    coverage *= mix(0.75, falloff(0.62, 0.82, gap), blur);
    albedo *= mix(1.0, 1.25 - 0.6 * gap, blur);
    through = 0.6;
    gloss = 0.06;
  } else if (substance == LEAF) {
    let world = in.world + vec3f(frame.worldCamera.x, frame.altitude, frame.worldCamera.y);
    let boughs = textureSampleLevel(detailTile, linearRepeat, world / 16.0, log2(max(footprint * 8.0, 1.0)));
    let leaves = textureSampleLevel(detailTile, linearRepeat, world.zxy / 4.0, log2(max(footprint * 32.0, 1.0)));
    let tuft = 0.55 * boughs.r + 0.45 * leaves.r;
    // Crowns fray at their outlines, where neither the billow nor its triangle is turned this way.
    coverage *= smoothstep(-0.06, 0.06, tuft + 1.2 * max(abs(dot(normal, dir)), 0.42 * abs(dot(face, dir))) - 0.93);
    normal = normalize(normal + (boughs.gba - 0.5) * 1.1 + (leaves.gba - 0.5) * 1.3);
    albedo *= 0.4 + 2.3 * tuft * tuft;
    through = 0.35;
  } else if (substance == BARK) {
    albedo = vec3f(0.2, 0.165, 0.125) * (0.8 + 0.4 * in.tint.a);
  } else if (substance == TIMBER) {
    albedo = vec3f(0.24, 0.19, 0.14) * (0.8 + 0.4 * in.tint.a);
  } else if (substance == RIG) {
    albedo = vec3f(0.35, 0.3, 0.24);
  } else if (substance == PAINT) {
    // Planked decks, and red below the waterline.
    let deck = smoothstep(0.8, 0.9, facing.y);
    let band = smoothstep(0.7, 0.72, in.surface.y);
    // Grime runs down from the scuppers.
    let streaks = textureSampleLevel(detailTile, linearRepeat, vec3f(in.body.z / 6.0, in.body.y / 40.0, in.tint.a), 0.0).g;
    albedo = mix(albedo, in.accent.rgb, band) * (0.72 + 0.4 * streaks);
    albedo = mix(albedo, vec3f(0.42, 0.34, 0.24), deck);
    albedo = mix(vec3f(0.16, 0.035, 0.025), albedo, smoothstep(-pixel.y, pixel.y, in.body.y - 0.12));
    gloss = 0.25;
  } else if (substance == TOWER) {
    albedo = mix(vec3f(0.78, 0.75, 0.69), albedo, stripe(in.body.y - 10.5, 2.4, pixel.y));
  } else if (substance == LAMP) {
    albedo = vec3f(0.1);
    gloss = 1.0;
    glow = LAMPLIGHT * 3.0 * dusk(in.world, 0.5);
  } else if (substance == ROOF) {
    // Ribs of corrugated iron, bleached and rusted in streaks down the slope.
    let wear = textureSampleLevel(detailTile, linearRepeat, vec3f(in.body.x / 24.0, in.body.z / 7.0, in.tint.a * 5.0), 0.0);
    albedo = mix(albedo * (0.7 + 0.6 * wear.g), vec3f(0.15, 0.07, 0.04), 0.8 * smoothstep(0.5, 0.85, wear.r + 0.5 * in.tint.a - 0.15));
    albedo *= 1.0 - 0.25 * falloff(0.06, 0.16, pixel.z) * smoothstep(0.3, 0.9, abs(fract(in.body.z * 5.0) - 0.5) * 2.0);
    gloss = 0.4;
  } else if (substance == PLASTER) {
    albedo = vec3f(0.78, 0.75, 0.69);
  } else if (substance == WALL) {
    // Windows with pale frames, in rows on every floor. Some are lit in the evening.
    let grime = textureSampleLevel(detailTile, linearRepeat, vec3f((in.body.x + in.body.z) / 6.0, in.body.y / 14.0, in.tint.a * 5.0), 0.0).r;
    albedo = in.accent.rgb * (0.7 + 0.45 * grime) * mix(0.75, 1.0, smoothstep(0.3, 1.4, in.body.y + grime));
    let sideways = abs(facing.x) > 0.5;
    let u = select(in.body.x, in.body.z, sideways) / 2.4;
    let w = select(pixel.x, pixel.z, sideways);
    // Upper floors begin above the gables of a house.
    let v = select(in.body.y, (in.body.y - 5.0) % 2.6 + 0.9, in.body.y > 5.4) - 1.85;
    let across = (fract(u) - 0.5) * 2.4;
    let pane = stripe(across, 0.42, w) * stripe(v, 0.5, pixel.y);
    let trim = stripe(across, 0.56, w) * stripe(v, 0.64, pixel.y);
    albedo = mix(mix(albedo, vec3f(0.7), trim), vec3f(0.03), pane);
    let home = fract(sin(dot(vec3f(floor(u), floor(in.body.y / 5.0), f32(sideways) + 7.0 * sign(facing.x + facing.z)), vec3f(12.9, 78.2, 37.7)) + in.tint.a * 91.0) * 43758.5);
    glow = LAMPLIGHT * pane * 0.22 * step(0.45, home) * dusk(in.world, in.tint.a) * (0.6 + 0.8 * home);
    // The lantern on the veranda.
    let lantern = vec3f(4.9, 2.3, 0.0) - in.body;
    glow += albedo * LAMPLIGHT * dusk(in.world, in.accent.a) * 0.5 * max(dot(facing, normalize(lantern)), 0.0) / (1.0 + dot(lantern, lantern));
  } else if (substance == SAIL) {
    albedo = vec3f(0.78, 0.74, 0.66);
    through = 0.7;
  } else if (substance == HIDE) {
    // Wet, and pale below.
    albedo = mix(in.accent.rgb, in.tint.rgb, smoothstep(0.15, 0.35, in.surface.x));
    gloss = 0.8;
  } else if (substance == FEATHER) {
    albedo = mix(in.tint.rgb, in.accent.rgb, smoothstep(0.84, 0.9, in.surface.x));
    through = 0.5;
  }

  // Foliage overlaps many times, so what covers nothing is not lit.
  if (coverage < 0.125) { return Covered(vec4f(0.0), 0u); }

  // By moonlight eyes are all but blind to red.
  albedo = mix(albedo, vec3f(dot(albedo, vec3f(0.06, 0.6, 0.34))), 0.8 * falloff(-0.14, -0.02, frame.sun.y));
  let sunlight = directLight(altitudeAt(in.world)) * (in.shade % 2.0);
  let sky = skyOver(in.world);
  let cosLight = dot(normal, frame.light);
  let direct = max(cosLight, 0.0) + through * max(-cosLight, 0.0) * 0.8;
  var color = albedo * (sunlight * direct * mix(occlusion, 1.0, 0.4) / PI
    + mix(ambient.ground * luminance(sky) / luminance(ambient.sky), sky, normal.y * 0.5 + 0.5) * occlusion);
  if (gloss > 0.0) {
    let h = normalize(frame.light - dir);
    let fresnel = 0.04 + 0.96 * schlick(dot(normal, -dir));
    color += gloss * (sunlight * max(cosLight, 0.0) * pow(max(dot(normal, h), 0.0), 40.0) * 0.25
      + fresnel * 0.4 * sky);
  }
  let haze = aerialPerspective(uv, range);
  let clouds = cloudsBefore(uv, range);
  color = ((color + glow) * haze.a + haze.rgb) * clouds.a + clouds.rgb;
  // Leaving out samples would break up what is this thin.
  if (slender) { color = mix(textureSampleLevel(scene, linearClamp, uv, 0.0).rgb, color, in.surface.w); }
  return covered(color, coverage, fract(in.accent.a + 0.5 * f32(front)), u32(in.shade / 2.0));
}

struct DecalVarying {
  @builtin(position) position: vec4f,
  @location(0) world: vec3f,
  @location(1) body: vec3f,
  @location(2) surface: vec2f,
  @location(3) @interpolate(flat) sunlight: vec3f,
  @location(4) @interpolate(flat) substance: u32,
  @location(5) @interpolate(flat) tint: vec4f,
  @location(6) @interpolate(flat) phase: f32,
}

/// Paint on the ground and the water.
@vertex
fn decalVertex(in: WorldVertex) -> DecalVarying {
  let substance = u32(in.surface.w * 255.0 + 0.5);
  var p = rotate(in.turn, in.position) * in.at.w + in.at.xyz;
  var ground = 0.0;
  if (substance == TRACK) { ground = max(landHeight(p), 0.0); }
  p.y += ground - altitudeAt(p);
  return DecalVarying(project(p), p, in.position, in.surface.xy, directLight(0.0) * (in.shade % 2.0), substance,
    vec4f(in.tint.rgb * in.tint.rgb, in.tint.a), in.phase);
}

@fragment
fn decalFragment(in: DecalVarying) -> @location(0) vec4f {
  let range = length(in.world);
  let footprint = range * frame.pixelAngle;
  let uv = screenUv(in.world);
  let world = vec3f(in.world.x + frame.worldCamera.x, 0.0, in.world.z + frame.worldCamera.y);
  let noise = textureSampleLevel(detailTile, linearRepeat, world / 8.0, log2(max(footprint * 16.0, 1.0)));
  let fine = textureSampleLevel(detailTile, linearRepeat, world.yzx / 2.0, log2(max(footprint * 64.0, 1.0)));
  let broad = textureSampleLevel(detailTile, linearRepeat, world.zyx / 64.0, log2(max(footprint * 2.0, 1.0)));
  let light = in.sunlight * max(frame.light.y, 0.0) / PI + skyOver(in.world);
  var albedo = in.tint.rgb;
  var alpha = 0.0;
  if (in.substance == SHADE) {
    // Seen through ripples, which bend the outline, and only when looking down into the water.
    let depth = max(-in.phase, 0.0);
    let p = in.body.xz + (noise.gb - 0.5) * 0.04 * depth / (1.0 + 0.2 * depth);
    let blur = 0.02 + 0.012 * depth;
    var shape = 0.0;
    if (in.tint.a > 0.5) {
      // A ray: wings that rise and fall, and a thin tail.
      let wings = abs(p.y + 0.05) - 0.3 * (1.0 - smoothstep(0.0, 0.5 + 0.03 * sin(frame.time * 1.8 + in.world.x * 0.01), abs(p.x)));
      shape = max(falloff(-blur, blur, wings), falloff(0.0, blur + 0.01, abs(p.x)) * step(0.0, p.y) * falloff(0.6, 0.75, p.y));
    } else {
      let trunk = abs(p.x) - 0.12 * sqrt(max(1.0 - sq((p.y + 0.1) / 0.42), 0.0)) * (1.0 - 0.7 * smoothstep(-0.1, 0.35, p.y));
      let fluke = max(abs(p.x) - 0.17, abs(p.y - 0.44 - 0.25 * abs(p.x)) - 0.05 + 0.2 * abs(p.x));
      let flippers = max(abs(p.x) - 0.3, abs(p.y + 0.22 - 0.35 * abs(p.x)) - 0.035);
      shape = falloff(-blur, blur, min(trunk + 0.02, min(fluke, flippers)));
    }
    let down = max(-in.world.y / range, 0.0);
    alpha = 0.75 * shape * exp(-0.16 * depth) * smoothstep(0.08, 0.4, down);
    albedo = vec3f(0.004, 0.012, 0.016);
  } else if (in.substance == TRACK) {
    let side = abs(in.surface.x - 0.5) * 2.0;
    alpha = 0.85 * falloff(0.35, 0.85, side + 0.7 * (noise.b - 0.5));
    albedo *= 0.75 + 0.5 * noise.r;
  } else {
    // White water behind the stern that calms into a lane, and the waves of the bow, which open out, break
    // into flecks and are lost among the others.
    let z = max(in.body.z, 0.0);
    let x = abs(in.body.x);
    let back = max(in.body.z + 0.5, 0.0);
    let pace = min(in.phase / 5.0, 1.3);
    let sway = (broad.g - 0.5) * (0.03 + 0.09 * back);
    let hull = 0.09 * sqrt(max(1.0 - sq(in.body.z * 2.0), 0.0));
    let churn = falloff(0.02, 0.1 + 0.05 * z, x + sway) * (0.95 * exp(-1.6 * z) + 0.35 * exp(-0.45 * z)) * smoothstep(0.35, 0.5, in.body.z + 0.05 * noise.b);
    let arm = exp(-sq((x - max(hull, 0.02 + 0.23 * back) - sway) / (0.016 + 0.055 * back))) * smoothstep(0.0, 0.2, back) * exp(-1.1 * back);
    let lapping = exp(-sq((x - hull) / 0.02)) * step(abs(in.body.z), 0.5);
    let cover = pace * (churn + 0.75 * arm + 0.35 * lapping);
    // Bubbles gather in the creases of the noise.
    let crease = 1.0 - (0.45 * noise.r + 0.35 * fine.r + 0.2 * broad.r);
    alpha = 0.75 * smoothstep(0.95 - 0.8 * cover, 1.3 - 0.8 * cover, crease + 0.25) * smoothstep(0.02, 0.3, cover) * falloff(3.0, 5.8, z);
    albedo = vec3f(0.75);
  }
  alpha *= liesOn(groundBehind(uv), range) * cloudsBefore(uv, range).a;
  if (alpha < 0.004) { discard; }
  let haze = aerialPerspective(uv, range);
  return vec4f(albedo * light * haze.a + haze.rgb, 1.0) * alpha;
}

struct ShadowVarying {
  @builtin(position) position: vec4f,
  @location(0) world: vec3f,
  @location(1) strength: f32,
  @location(2) @interpolate(flat) samples: u32,
}

/// The same shapes, laid flat on the ground along the light.
@vertex
fn shadowVertex(in: WorldVertex) -> ShadowVarying {
  let substance = u32(in.surface.w * 255.0 + 0.5);
  // Trees lose their shadows before their coarsest version. Behind the camera, those take no more time.
  let near = select(1.0, falloff(0.7 * shadowSight(), shadowSight(), length(in.at.xyz) / max(in.at.w, 0.3)), substance <= LEAF);
  if (near <= 0.0) { return ShadowVarying(vec4f(0.0, 0.0, 0.0, -1.0), vec3f(0.0), 0.0, 0u); }
  let p = placed(in, substance);
  let steep = max(frame.light.y, 0.12);
  // Where the light would meet level ground, and from there on where it meets the slope.
  let level = max(altitudeAt(p.xyz) - altitudeAt(in.at.xyz), 0.0) / steep;
  var q = p.xyz - frame.light * level;
  let field = sampleTerrain(q.xz, terrainLevel(q.xz));
  let slope = field.ba * step(0.0, field.r);
  let climb = dot(slope, frame.light.xz);
  let further = clamp((altitudeAt(q) - max(field.r, 0.0)) / max(steep - climb, 0.12), -level, 40.0);
  let ground = max(field.r, 0.0) - climb * further;
  q -= frame.light * further;
  q.y += ground - altitudeAt(q);
  // Stretched down a cliff they would no longer look like shadows.
  let cliff = max(smoothstep(0.5, 1.1, length(slope)), smoothstep(5.0, 18.0, altitudeAt(in.at.xyz) - ground));
  // Ground that turns away from the light has less to lose.
  let facing = (frame.light.y - climb) / sqrt(1.0 + dot(slope, slope));
  let direct = luminance(directLight(ground)) * (in.shade % 2.0) * max(facing, 0.0) / PI;
  let strength = direct / (direct + luminance(skyOver(q)));
  let clip = project(q);
  let range = length(q);
  let uv = clamp(vec2f(clip.x, -clip.y) / max(clip.w, 0.1) * 0.5 + 0.5, vec2f(0.0), vec2f(1.0));
  // Fronds let light through.
  let veil = near * (1.0 - cliff) * select(1.0, 0.75, substance == FROND);
  return ShadowVarying(clip, q, 0.85 * veil * strength * p.w * aerialPerspective(uv, range).a, u32(in.shade / 2.0));
}

@fragment
fn shadowFragment(in: ShadowVarying) -> Covered {
  let range = length(in.world);
  let uv = screenUv(in.world);
  let seen = liesOn(groundBehind(uv), range);
  let texel = min(vec2u(uv * frame.size), vec2u(frame.size) - 1u);
  let alpha = in.strength * seen * textureLoad(resolvedClouds, texel, 0).a;
  if (alpha < 0.004) { discard; }
  return Covered(vec4f(0.0, 0.0, 0.0, alpha), in.samples);
}
