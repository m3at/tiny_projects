// Everything built, except for the film of the petals and the ribbon. Needs frame, air, surroundings, light, room and
// surfaces before it.

struct Object {
  // Rows of the matrix that takes a part to where it is, relative to the camera.
  x: vec4f, y: vec4f, z: vec4f,
  low: vec3f, seed: f32,
  size: vec3f,
  // Which entry of `thingLight` applies, and 16 more for an image in the water.
  thing: f32,
  uv: vec3f,
  // 1 for what is in the lounge, whose surroundings are the room, and up to 2 for what floats in it.
  room: f32,
}
var<storage, read> objects: array<Object>;

struct Vertex {
  @location(0) position: vec4u,
  @location(1) normal: vec2f,
  @location(2) uv: vec2f,
  @location(3) light: vec4f,
}

/// Light on what floats in the lounge, in the order of `Vertex.light`.
const FLOATING_LIGHT = vec4f(0.14, 0.3, 0.1, 1.0);
/// How much brighter earthshine is on it than it would be, so that eyes that see the Earth itself notice it.
const EARTHSHINE = 5.0;
const THROUGH_PAPER = 1.5;

/// In the lounge: the lantern behind the child, and where its breath meets the glass.
const LANTERN = vec3f(2.3, 1.1, 0.2);
const BREATH = vec3f(5.17, 0.55, -2.67);

const CLIMBER = 0.0;
const PORT = 2.0;
const STATION = 3.0;
/// Metres, as in tools/blender/kit.py.
const WIRE_RANGE = 0.12;

struct SolidVarying {
  @builtin(position) position: vec4f,
  @location(0) p: vec3f,
  @location(1) normal: vec3f,
  @location(2) uv: vec2f,
  @location(3) light: vec4f,
  @location(4) @interpolate(flat, either) material: u32,
  @location(5) @interpolate(flat, either) tone: f32,
  @location(6) @interpolate(flat, either) object: u32,
  // Where it is on its part.
  @location(7) local: vec3f,
}

fn placed(o: Object, position: vec4u) -> vec3f {
  let q = vec4f(o.low + vec3f(position.xyz) / 65535.0 * o.size, 1.0);
  return vec3f(dot(o.x, q), dot(o.y, q), dot(o.z, q));
}

@vertex
fn solidVertex(v: Vertex, @builtin(instance_index) i: u32) -> SolidVarying {
  let o = objects[i];
  var p = placed(o, v.position);
  // What is under water ends at its surface.
  if (o.thing == PORT) { p.y = max(p.y, seaBelow(p)); }
  if (o.thing > 15.5) { p.y = min(p.y, seaBelow(p)); }
  var n = vec3f(v.normal.x, 1.0 - abs(v.normal.x) - abs(v.normal.y), v.normal.y);
  if (n.y < 0.0) {
    let folded = (1.0 - abs(n.zx)) * select(vec2f(-1.0), vec2f(1.0), n.xz >= vec2f(0.0));
    n = vec3f(folded.x, n.y, folded.y);
  }
  var normal = vec3f(dot(o.x.xyz, n), dot(o.y.xyz, n), dot(o.z.xyz, n));
  let material = v.position.w & 255u;
  var tone = f32(v.position.w >> 8u) / 255.0;
  if (material == WIRE || material == FILAMENT) {
    // The tone tells the radius, and passes on how many pixels that is.
    let radius = tone * WIRE_RANGE;
    let pixel = frame.pixelAngle * length(p);
    tone = radius / pixel;
    p += normalize(normal) * max(THINNEST * pixel - radius, 0.0);
    normal = wireNormal(normalize(normal), p, tone);
  }
  let light = v.light * v.light * vec4f(LAMP_RANGE, 1.0, 1.0, 1.0);
  return SolidVarying(project(p), p, normal, o.uv.xy + v.uv * o.uv.z, light, material, tone, i, o.low + vec3f(v.position.xyz) / 65535.0 * o.size);
}

@vertex
fn solidShadowVertex(v: Vertex, @builtin(instance_index) i: u32) -> @builtin(position) vec4f {
  return castAt(placed(objects[i], v.position));
}

/// Radius of the calm water within the ring of the port.
const LAGOON = 176.0;

/// How much an image in the water shows, from a point that a ray meets behind the surface, `high` metres up in truth.
/// Wavelets break it up, the more so the higher it is.
fn inWater(p: vec3f, high: f32) -> f32 {
  let dir = normalize(p);
  let q = dir * (seaBelow(p) / dir.y);
  let place = q.xz - frame.origin.xz;
  let distance = length(q);
  let calm = smoothstep(LAGOON + 4.0, LAGOON - 2.0, length(place));
  let t = frame.time;
  let ripple = noise3(vec3f(place * vec2f(1.1, 1.6) + vec2f(t * 0.25, 0.0), t * 0.45)) * 0.6 +
    noise3(vec3f(place * 3.7 - vec2f(0.0, t * 0.5), t * 0.8)) * 0.4;
  let seen = saturate(1.6 - distance * frame.pixelAngle * 2.5);
  let rough = mix(2.6, 0.85, calm);
  // The share of facets that are tilted so that the image stays.
  let spread = high / (high + 26.0 / rough);
  let broken = mix(1.0 - 0.62 * spread, smoothstep(0.75 * spread, 0.75 * spread + 0.30, ripple + 0.12), seen);
  let angle = abs(dir.y);
  let fresnel = 0.02 + 0.98 * pow(1.0 - angle, 5.0);
  return saturate(fresnel * broken * mix(0.55 * exp(-high / 60.0), 0.96, calm));
}

/// What a surface in the terminal hall mirrors: its roof or its floor rather than the sky and the sea.
fn inHall(q: vec3f, ray: vec3f, sky: vec3f, lamp: vec3f) -> vec3f {
  let to = select(q.y - 4.6, 11.2 - q.y, ray.y > 0.0);
  let hit = length(q.xz + ray.xz * to / max(abs(ray.y), 0.02));
  let r = length(q.xz);
  let wood = vec3f(0.30, 0.18, 0.09) * (lightFromBelow() * 0.10 + lamp * 0.35);
  let roof = smoothstep(100.0, 48.0, hit) * max(smoothstep(33.0, 36.0, hit), step(46.3, r)) * smoothstep(67.0, 64.0, r);
  // Past its edge, posts and panes stand before the sky.
  let open = mix(1.0, 0.25, smoothstep(50.0, 90.0, hit) * smoothstep(54.5, 53.0, r));
  return mix(sky, wood, roof) * open;
}

/// How place and texture coordinates change towards the pixels beside.
struct Neighbours { px: vec3f, py: vec3f, ux: vec2f, uy: vec2f }
fn neighbours(v: SolidVarying) -> Neighbours { return Neighbours(dpdx(v.p), dpdy(v.p), dpdx(v.uv), dpdy(v.uv)); }

/// Radiance of a surface.
fn solidLight(v: SolidVarying, to: Neighbours, image: bool) -> vec3f {
  let o = objects[v.object];
  let thing = o.thing - select(0.0, 16.0, image);
  let turned = vec3f(1.0, select(1.0, -1.0, image), 1.0);
  // Where it is in truth, if this is its image in the water.
  var p = v.p;
  if (image) { p.y = 2.0 * seaBelow(p) - p.y; }
  var geometric = normalize(v.normal) * turned;
  let above = p.y - seaBelow(p);
  let distance = length(v.p);
  let view = -v.p / distance * turned;
  var n = geometric;
  if (dot(n, view) < -0.15) {
    // The reverse of a thin sheet.
    n = -n;
    geometric = n;
  }
  let pixel = distance * frame.pixelAngle / max(abs(dot(n, view)), 0.2);
  // The ray along the directions in which u and v grow, and into the surface.
  let across = cross(to.py, v.normal);
  let up = cross(v.normal, to.px);
  let alongU = normalize(across * to.ux.x + up * to.uy.x + 1e-9) * sign(dot(to.px, across));
  let alongV = normalize(across * to.ux.y + up * to.uy.y + 1e-9) * sign(dot(to.px, across));
  let ray = v.p / distance;
  let inward = vec3f(dot(ray, alongU), dot(ray, alongV), abs(dot(ray, normalize(v.normal))));
  var s: Surface;
  if (image) {
    s = materialInWater(v.material, v.uv, v.tone, o.seed, p, v.local, n, inward, pixel);
  } else {
    s = materialAt(v.material, v.uv, v.tone, o.seed, p, v.local, n, inward, pixel);
  }
  if (thing == STATION && v.material == PANEL) {
    let skin = hull(v.uv, pixel);
    s.albedo = skin.rgb;
    s.rough = skin.a;
  }
  if (thing == PORT) {
    // Wet and overgrown where waves reach.
    let wet = smoothstep(0.95, 0.35, above + 0.35 * noise3(vec3f(v.uv * 1.3, 2.0)));
    s.albedo *= mix(vec3f(1.0), vec3f(0.26, 0.29, 0.22), wet);
    s.rough = mix(s.rough, 0.22, wet * 0.8);
  }
  n = s.normal;
  let nv = max(dot(n, view), 0.03);
  let sun = thingLight[u32(thing)].rgb;
  let shade = select(0.0, 1.0, dot(geometric, scene.light) > 0.0);
  var lit = 0.0;
  if (image) {
    // The sea blurs it, so that rough guesses do for shadows, and below for what it mirrors itself.
    lit = shade * saturate(v.light.z * 1.6);
  } else if (shade > 0.0 && any(sun > vec3f(0.0))) {
    // From within arm's length, the pixels of the shadow map would show.
    if (distance < 1.6) { lit = softShadowAt(p, geometric, 2.7); } else { lit = shadowAt(p, geometric); }
  }
  // A night in space is exposed for starlight. Lamps that are smaller than a pixel would add up to a glare in it.
  let lamps = lampLevel() * select(1.0 / (1.0 + sq(distance * frame.pixelAngle / 40.0)), scene.portLamps, thing == PORT);

  // How directly the sun shines on it.
  var facing = vec3f(max(dot(n, scene.light), 0.0));
  if (thing == STATION) {
    // Light goes a little way into ceramic, and comes out redder. It shows where the sun only grazes.
    facing *= mix(vec3f(1.35, 0.95, 0.68), vec3f(1.0), smoothstep(0.0, 0.45, facing.x));
  }
  if (v.material == WIRE && !image) {
    let round = roundness(v.tone);
    facing = mix(vec3f(wireFacing(view)), facing, round);
    if (round < 1.0 && any(sun > vec3f(0.0))) { lit = mix(shadowAt(p, scene.light), lit, round); }
  }
  if (v.material == RADIATOR && thing == STATION) {
    // Pleated from pipe to pipe, 0.55 m each, and thin enough to let some light through, warmer. From afar, both slopes
    // together.
    let slope = 0.26 * vec2f(1.0, -1.0);
    let sides = dot(n, scene.light) * cos(slope) + dot(alongV, scene.light) * sin(slope);
    let front = max(sides, vec2f(0.0));
    let back = max(-sides, vec2f(0.0));
    let first = step(0.5, fract(v.uv.y / 1.1));
    let near = resolved(1.1, pixel);
    facing = vec3f(mix(0.5 * (front.x + front.y), mix(front.x, front.y, first), near)) +
      vec3f(0.42, 0.30, 0.17) * mix(0.5 * (back.x + back.y), mix(back.x, back.y, first), near);
    lit = shadowAt(p, geometric);
  }

  if (v.material == NIGHT) {
    // The child against the Earth: next to nothing, a line of lamplight from behind on what turns away from us, and
    // a fainter one of the Earth and its cities.
    let rim = pow(1.0 - nv, 5.0);
    let lantern = normalize(scene.climber + LANTERN - v.p);
    var faint = LAMP * lamps * (0.006 + 5.0 * rim * smoothstep(0.0, 0.9, dot(n, lantern)));
    faint += environment(reflect(-view, n), 0.3) * 1.2 * rim;
    faint += sun * lit * facing * (0.004 + 0.12 * rim);
    return faint * frame.exposure;
  }

  let share = mirrored(s.mirror, s.rough, nv);
  let bounce = reflect(-view, n);
  // What floats is no longer where its light was baked.
  let afloat = saturate(o.room - 1.0);
  let baked = mix(v.light, FLOATING_LIGHT, afloat);
  let occlusion = baked.w;
  var diffuse = vec3f(0.0);
  var glossy = vec3f(0.0);
  // Written so that nothing of the room is left in the shader for images.
  let around = irradiance(n);
  if (!image && o.room > 0.5) {
    let q = v.p - scene.climber;
    diffuse = mix(windowLight(q, n, baked), around / PI * EARTHSHINE, afloat);
    // Sunlight that the floor and the furniture pass on.
    diffuse += sun / PI * 0.022 * (v.light.y + v.light.z) * vec3f(1.0, 0.72, 0.5);
    // What a surface mirrors is only looked for where it shows.
    let shows = smoothstep(0.06, 0.09, max(share.r, share.g));
    glossy = diffuse * 0.6;
    if (shows > 0.0) {
      // Rough surfaces mirror mostly what is near them.
      let seen = roomAlong(q + n * 0.01, bounce, s.rough) * mix(1.0, occlusion, saturate(0.4 + s.rough * 0.6));
      glossy = mix(glossy, seen, shows);
    }
  } else {
    let up = lightFromAbove();
    let down = lightFromBelow();
    let even = mix(down, up, 0.5 + 0.5 * n.y) + 1e-12;
    diffuse = (down * v.light.y + up * v.light.z) * around / even / PI;
    glossy = around / PI * occlusion;
  }
  if (!image && o.room < 0.5) {
    // Rough metal gathers light from more than one lobe can tell.
    glossy = mix(environment(bounce, s.rough), around / PI, 0.4 * s.rough + 0.1) * saturate(pow(nv + occlusion, exp2(-16.0 * s.rough - 1.0)) - 1.0 + occlusion);
    if (thing == PORT && above > 4.5 && above < 10.4) { glossy = inHall(p - frame.origin, bounce, glossy, LAMP * lamps); }
  }
  var lamp = LAMP * lamps * baked.x;
  if (!image && thing == CLIMBER && o.room < 0.5) {
    // The lines of light in the ribs of the cage are all around it, most of them beside and below.
    lamp += LAMP * lamps * scene.docking * 0.22 * (1.0 - 0.55 * n.y) * occlusion;
  }
  diffuse += lamp;
  var light = s.albedo * (1.0 - share) * (diffuse + sun / PI * lit * facing);
  light += share * (glossy + lamp * 0.35 * saturate(1.0 - s.rough));
  if (lit > 0.0) { light += sun * lit * min(highlight(s, n, view, scene.light), vec3f(60.0)); }
  light += s.glow * lamps;

  if (v.material == LEAF || v.material == FOLDED) {
    // Leaves and thin paper let light through.
    let through = select(vec3f(0.55, 0.42, 0.26), vec3f(1.3, 1.5, 0.5), v.material == LEAF) * s.albedo;
    light += sun / PI * shadowAt(p, -geometric) * max(-dot(n, scene.light), 0.0) * through;
  }

  if (!image && afloat > 0.0 && (v.material == DRAWING || v.material == FOLDED)) {
    // The Earth shows through paper, blurred, and through crayon in its colours.
    light += roomAlong(v.p - scene.climber, -view, 0.08) * s.albedo * THROUGH_PAPER * afloat;
  }

  if (v.material == WIRE || v.material == FILAMENT) { light *= min(v.tone / THINNEST, 1.0); }
  let air = airNear(v.p, u32(thing));
  return (light * air.through + air.light) * frame.exposure;
}

/// Neither blends nor discards, so that the GPU can leave out what is hidden.
@fragment
fn solidFragment(v: SolidVarying) -> @location(0) vec4f { return vec4f(solidLight(v, neighbours(v), false), 1.0); }

/// An image in the water, over the sea. Those of what is nearest are drawn first, and hide the others.
@fragment
fn mirroredFragment(v: SolidVarying) -> @location(0) vec4f {
  let seen = inWater(v.p, max(seaBelow(v.p) - v.p.y, 0.0));
  // Derivatives need all pixels, so that there is no way out before this.
  let to = neighbours(v);
  if (seen <= 0.012) { return vec4f(0.0); }
  return vec4f(solidLight(v, to, true), 1.0) * seen;
}

/// Panes. What they mirror is added; almost all passes through them.
@fragment
fn glassFragment(v: SolidVarying) -> @location(0) vec4f {
  let distance = length(v.p);
  let view = -v.p / distance;
  var n = normalize(v.normal);
  let outside = dot(n, view) > 0.0;
  if (!outside) { n = -n; }
  let nv = saturate(dot(n, view));
  // Two faces with a coating.
  let share = select(0.004, 0.012, outside) + 0.6 * pow(schlick(nv), 1.25);
  let ray = reflect(-view, n);
  let q = v.p - scene.climber;
  var light = vec3f(0.0);
  let climbs = objects[v.object].thing < 0.5;
  if (!climbs || (outside && scene.inside < 0.5)) {
    light = environment(ray, 0.0);
  } else if (share > 0.012 || frame.exposure > 64.0) {
    // By day, the lounge only shows in panes seen aslant.
    light = roomAlong(q * vec3f(0.995, 1.0, 0.995), ray, 0.02);
  }
  light *= share;
  let sun = thingLight[u32(objects[v.object].thing)].rgb;
  if (any(sun > vec3f(0.0))) {
    let s = Surface(vec3f(0.0), 0.045, vec3f(0.03), n, vec3f(0.0));
    light += sun * min(highlight(s, n, view, scene.light), vec3f(20.0)) * shadowAt(v.p, n);
  }
  var cover = share + 0.01;
  if (v.material == FLOOR_GLASS) {
    // Dots against slipping, denser towards the edge.
    let edge = max(abs(v.uv.x) - 0.60, abs(v.uv.y) - 0.115 * (v.uv.x + 4.3)) ;
    let size = mix(0.0, 0.34, smoothstep(-0.10, 0.12, edge));
    let grid = fract(v.uv / 0.024 + 0.5) - 0.5;
    let pixel = distance * frame.pixelAngle / max(nv, 0.2) / 0.024;
    let dot = mix(smoothstep(size + pixel, size - pixel, length(grid)), PI * size * size, saturate(pixel * 1.5 - 0.3));
    let frit = select(0.0, dot, size > 0.02) * 0.32;
    let lit = windowLight(q, vec3f(0.0, 1.0, 0.0), vec4f(0.0, 0.5, 0.4, 0.0)) + LAMP * lampLevel() * 0.05 + sun / PI * shadowAt(v.p, n) * saturate(scene.light.y);
    light = mix(light, vec3f(0.11, 0.105, 0.10) * lit, frit);
    cover = mix(cover, 1.0, frit);
  }
  if (scene.breath > 0.0 && climbs) {
    let away = q - BREATH;
    let fog = scene.breath * exp(-dot(away, away) / 0.007) * (0.6 + 0.8 * noise3(q * 38.0));
    light = mix(light, environment(-view, 0.35) + vec3f(0.55, 0.5, 0.45) * lampLevel() * 0.45, saturate(fog));
    cover = mix(cover, 1.0, saturate(fog) * 0.7);
  }
  return vec4f(light * frame.exposure, cover);
}

/// Points relative to the camera at which to know the sunlight.
var<storage, read> thingPlaces: array<vec4f>;
var<storage, read_write> thingLightOut: array<vec4f>;
@compute @workgroup_size(8)
fn lightThings(@builtin(global_invocation_id) id: vec3u) {
  let p = thingPlaces[id.x].xyz;
  let q = (p - frame.origin) * 1e-3;
  let c = q + vec3f(0.0, EARTH_KM, 0.0);
  let r = length(c);
  let height = (dot(q, q) + 2.0 * EARTH_KM * q.y) / (r + EARTH_KM);
  let strength = select(frame.sunlight, frame.moonlight, scene.moonlit > 0.5);
  thingLightOut[id.x] = vec4f(strength * lightReaching(height, dot(c, scene.light) / r), 0.0);
  // Where the camera is in the midst of a thing, the air ahead.
  let far = max(length(p), 500.0);
  let ahead = p + frame.forward * (far - length(p));
  let air = airBefore(normalize(select(frame.forward, ahead, dot(ahead, ahead) > 1.0)) * far);
  thingLightOut[THINGS + id.x] = vec4f(air.light, far);
  thingLightOut[2u * THINGS + id.x] = vec4f(max(air.through, vec3f(1e-6)), 0.0);
  if (id.x < 2u) { thingLightOut[3u * THINGS + id.x] = vec4f(irradiance(vec3f(0.0, 1.0 - 2.0 * f32(id.x), 0.0)), 0.0); }
}
