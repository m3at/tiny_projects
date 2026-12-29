// Cloud field lookups, shared by the marcher, the light volume, the trainer and anything that
// receives cloud shadows.
//
// The field is a toroidal clipmap: CLIP_LEVELS nested boxes centred on the camera, each with
// twice the voxel size of the last, stacked along the height axis of one 3D texture. Horizontal
// addressing wraps, so moving only refreshes the bricks that enter a level.
//   clipField: r = signed distance to what the billows never leave (m), g = mean density,
//              b = billow amplitude (m), a = height above the condensation level (m), see `packClip`
//   lightField: r = optical depth to the sun, g = to the zenith, b = to the ground

var clipField: texture_3d<f32>;
var lightField: texture_3d<f32>;
var shapeTile: texture_3d<f32>;
var detailTile: texture_3d<f32>;

/// Noise from a tile, blurred so that nothing smaller than so many of its texels remains.
fn shapeAt(p: vec3f, texels: f32) -> vec4f {
  return textureSampleLevel(shapeTile, linearRepeat, p, log2(max(texels, 1.0)));
}
fn detailAt(p: vec3f, texels: f32) -> vec4f {
  return textureSampleLevel(detailTile, linearRepeat, p, log2(max(texels, 1.0)));
}

const CLIP_LEVELS = 5u;
const CLIP_SIZE = 256.0;
const LIGHT_SIZE = 128.0;
const VOXEL = 32.0;
const CLOUD_FLOOR = 500.0;
const CLOUD_HEIGHT = 4096.0;
const CLOUD_CEILING = CLOUD_FLOOR + CLOUD_HEIGHT;
const CLOUD_RANGE = 62000.0;
// Half extent of level 0 that is always resident, whatever the camera's position in a brick.
const CLIP_RESIDENT = 112.0 * VOXEL;

// Periods divide WORLD_WRAP, so wrapping the camera's coordinates never shows.
const SHAPE_PERIOD = 4096.0;
const DETAIL_PERIOD = 512.0;
const DETAIL_AMPLITUDE = 84.0;
// Texels per side of those tiles.
const TILE_SIZE = 128.0;
// Close to the camera the detail tile is reused at a finer scale.
const FINE_PERIOD = 128.0;
const FINE_FOOTPRINT = 5.0;
const FINEST_PERIOD = 32.0;
const FINEST_FOOTPRINT = 0.7;

// Extinction of the cloud core (1/m), after delta-scaling away the diffraction peak.
const EXTINCTION = 0.13;

fn clipLevel(p: vec3f, bias: f32) -> u32 {
  let extent = max(abs(p.x), abs(p.z)) * (1.0 + 0.2 * bias);
  return u32(clamp(ceil(log2(max(extent, 1.0) / CLIP_RESIDENT)), 0.0, f32(CLIP_LEVELS - 1u)));
}

fn stackedCoord(xz: vec2f, height: f32, level: u32, size: f32, voxel0: f32) -> vec3f {
  let voxel = voxel0 * f32(1u << level);
  let slices = size * 0.5 / f32(1u << level);
  let base = size - size / f32(1u << level);
  let slice = clamp(height / voxel, 0.5, slices - 0.5) + base;
  return vec3f(xz / (voxel * size), slice / size);
}

// Lookups take a point in cloud space, with y measured from CLOUD_FLOOR. The functions ending in
// "At" return just the coordinates, for entry points that sample the texture themselves: passing a
// texture on to a function adds to the time the pipeline takes to compile.

fn clipAt(c: vec3f, level: u32) -> vec3f { return stackedCoord(c.xz, c.y, level, CLIP_SIZE, VOXEL); }

// Eight bits are enough for each value in the range that matters: phones have little memory for a page.
// Heights only matter near the condensation level, but have to grow evenly from one voxel to the next.
const CLIP_RANGE = vec4f(1640.0, 1.0, 510.0, 510.0);
const CLIP_LEAST = vec4f(-840.0, 0.0, 0.0, -300.0);

fn clipRange(level: u32) -> vec4f { return vec4f(CLIP_RANGE.xyz, CLIP_RANGE.w * max(f32(1u << level) * 0.5, 1.0)); }
fn clipLeast(level: u32) -> vec4f { return vec4f(CLIP_LEAST.xyz, CLIP_LEAST.w * max(f32(1u << level) * 0.5, 1.0)); }

fn packClip(field: vec4f, level: u32) -> vec4f { return (field - clipLeast(level)) / clipRange(level); }

fn sampleClip(c: vec3f, level: u32) -> vec4f {
  return textureSampleLevel(clipField, linearRepeat, clipAt(c, level), 0.0) * clipRange(level) + clipLeast(level);
}

fn meanDensity(c: vec3f, level: u32) -> f32 {
  let inside = step(0.0, c.y) * step(c.y, CLOUD_HEIGHT);
  return sampleClip(c, level).g * inside;
}

fn toCloudSpace(p: vec3f) -> vec3f {
  return vec3f(p.x + frame.cloudCamera.x, altitudeAt(p) - CLOUD_FLOOR, p.z + frame.cloudCamera.y);
}

/// Where a camera ray enters and leaves the layer that contains the clouds; the second is not greater
/// than the first on a miss.
fn cloudLayer(dir: vec3f) -> vec2f {
  let ceiling = intersectShell(dir, CLOUD_CEILING);
  let base = intersectShell(dir, CLOUD_FLOOR);
  var layer = vec2f(0.0, select(ceiling.y, base.x, base.x > 0.0));
  if (frame.altitude > CLOUD_CEILING) {
    if (ceiling.x < 0.0) { return vec2f(CLOUD_RANGE, 0.0); }
    layer.x = ceiling.x;
  } else if (frame.altitude < CLOUD_FLOOR) {
    layer = vec2f(max(base.y, 0.0), ceiling.y);
  }
  return vec2f(layer.x, min(layer.y, CLOUD_RANGE));
}

// The furthest that the noise displaces the envelope outwards: billows in units of their amplitude,
// detail in metres.
const ENVELOPE_REACH = 0.54;
const DETAIL_REACH = DETAIL_AMPLITUDE * 0.6;
// The same for the flat base.
const BASE_REACH = 45.0;

/// Distance that is certainly free at a depth `d` outside billows of an amplitude, which make the surface
/// approach faster than one moves.
fn billowGap(d: f32, amplitude: f32) -> f32 { return d / (1.0 + step(0.0, d) * amplitude / 250.0); }

struct CloudSample {
  density: f32,
  // Distance (m) that is certainly free of cloud when positive.
  gap: f32,
  // Depth (m) below the displaced surface.
  depth: f32,
  // Whether the surface bulges out (positive) or folds in here, for billows and for detail.
  relief: vec2f,
  // Mean density around the point, as in clipField.
  mean: f32,
}

fn emptySpace(gap: f32) -> CloudSample { return CloudSample(0.0, gap, 0.0, vec2f(0.0), 0.0); }

fn sampleShape(c: vec3f) -> vec4f {
  return shapeAt(c / SHAPE_PERIOD, 0.0);
}

/// Displacement of the envelope in units of the billow amplitude, within about ±0.55.
fn shapeRelief(shape: vec4f) -> f32 { return 0.65 * shape.r + 0.45 * shape.b - 0.52; }

/// The same for cumulus, where small amplitudes belong to small clouds, whose billows are smaller, too.
fn cumulusRelief(shape: vec4f, amplitude: f32) -> f32 {
  return mix(shape.b - 0.52, shapeRelief(shape), smoothstep(60.0, 240.0, amplitude));
}

/// Share of the full density at a signed distance to the surface: clouds that dissolve are thin.
fn coreDensity(d: f32, amplitude: f32) -> f32 {
  return (0.8 + 0.2 * smoothstep(0.0, 260.0, -d)) * mix(0.35, 1.0, smoothstep(10.0, 60.0, amplitude));
}

/// Density at full detail. `footprint` is the size in metres below which detail is filtered out.
fn sampleCloud(c: vec3f, level: u32, footprint: f32) -> CloudSample {
  if (c.y < 0.0 || c.y > CLOUD_HEIGHT) { return emptySpace(max(-c.y, c.y - CLOUD_HEIGHT)); }
  let field = sampleClip(c, level);
  let outside = max(field.r - DETAIL_REACH, -field.a - BASE_REACH);
  if (outside > 0.0) { return emptySpace(outside + 8.0); }

  let shape = sampleShape(c);
  let billow = cumulusRelief(shape, field.b);
  var d = field.r + field.b * (ENVELOPE_REACH - billow);
  if (d > DETAIL_REACH) { return emptySpace(billowGap(d - DETAIL_REACH, field.b) + 8.0); }

  let warp = (shape.gab - 0.5) * 90.0;
  // Texels of the detail are as wide as pixels of the march, which are twice as wide as those of the screen.
  let texels = 2.0 * footprint * TILE_SIZE;
  let detail = detailAt((c + warp) / DETAIL_PERIOD, texels / DETAIL_PERIOD);
  // Crowns boil into billows; bases, lee sides and whatever dissolves shred into wisps.
  let boil = smoothstep(20.0, 70.0, field.b);
  let crisp = boil * smoothstep(0.0, 60.0, field.a);
  let scale = mix(1.45, 1.0, boil);
  var relief = scale * (mix(detail.g * 0.8, detail.r, crisp) - 0.45);
  var fold = relief;
  // The finest billows cannot reach points this far outside the surface, nor be seen deep inside.
  let depth = DETAIL_AMPLITUDE * relief - d;
  if (footprint < FINE_FOOTPRINT && depth > -0.17 * DETAIL_AMPLITUDE && depth < 60.0) {
    let fine = detailAt((c + warp * 0.3).zxy / FINE_PERIOD, texels / FINE_PERIOD);
    let near = falloff(FINE_FOOTPRINT * 0.4, FINE_FOOTPRINT, footprint);
    let bump = near * (mix(fine.g * 0.8, fine.r, crisp) - 0.45);
    relief += 0.3 * scale * bump;
    fold += 0.6 * bump;
    if (footprint < FINEST_FOOTPRINT) {
      let finest = detailAt((c + warp * 0.1).yzx / FINEST_PERIOD, texels / FINEST_PERIOD);
      let bump = falloff(FINEST_FOOTPRINT * 0.4, FINEST_FOOTPRINT, footprint) * (mix(finest.g * 0.8, finest.r, crisp) - 0.45);
      relief += 0.08 * scale * bump;
      fold += 0.6 * bump;
    }
  }
  d = max(d - DETAIL_AMPLITUDE * relief, -field.a - mix(90.0, 40.0, boil) * relief);
  let softness = mix(18.0, 5.0, crisp) + footprint;
  let edge = smoothstep(0.0, 1.0, -d / softness);
  return CloudSample(edge * coreDensity(d, field.b), max(d * 0.5, 0.0), max(-d, 0.0), vec2f(billow, fold), field.g);
}

fn lightAt(c: vec3f, level: u32) -> vec3f { return stackedCoord(c.xz, c.y, level, LIGHT_SIZE, VOXEL * 2.0); }

fn sampleLight(c: vec3f, level: u32) -> vec3f {
  return textureSampleLevel(lightField, linearRepeat, lightAt(c, level), 0.0).rgb;
}

/// Where lightField holds the optical depth from a camera-relative point to the sun, and in w a
/// factor to apply to it.
fn opticalDepthAt(p: vec3f) -> vec4f {
  var q = p;
  let height = altitudeAt(p) - CLOUD_FLOOR;
  if (height > CLOUD_HEIGHT) { return vec4f(0.0); }
  if (height < 0.0) { q += frame.light * min(-height / max(frame.light.y, 0.02), CLOUD_RANGE); }
  let extent = max(abs(q.x), abs(q.z));
  let fade = falloff(CLOUD_RANGE * 0.8, CLOUD_RANGE, extent);
  return vec4f(lightAt(toCloudSpace(q), clipLevel(q, 0.0)), fade);
}

const LIGHTNING_COLOR = vec3f(0.72, 0.82, 1.0);

/// Light from a lightning flash that is diffused through the cloud around it. It falls off within a few hundred
/// metres, for all of a small cloud lies near its channel and would be a flat patch of white.
fn flashAt(p: vec3f) -> vec3f {
  let r = distance(p, frame.flash.xyz);
  // At night, eyes and film are far more sensitive.
  return LIGHTNING_COLOR * frame.flash.w * mix(36.0, 1.2, frame.night) * exp(-r / 600.0) / (1.0 + sq(r / 320.0));
}

/// Fraction of direct and forward-scattered sunlight left at an optical depth.
fn shadowing(tau: f32) -> f32 {
  // Much of the light removed from the beam still arrives from close to the sun's direction.
  return 0.9 * exp(-tau) + 0.1 / (1.0 + 0.35 * tau);
}

/// `shadowing` at a camera-relative point.
fn cloudShadow(p: vec3f) -> f32 {
  let at = opticalDepthAt(p);
  return shadowing(at.w * textureSampleLevel(lightField, linearRepeat, at.xyz, 0.0).r);
}

struct CloudLayer {
  // Radiance towards the camera, and transmittance.
  @location(0) color: vec4f,
  // Transmittance-weighted distance in metres.
  @location(1) distance: vec4f,
}

/// Lays clouds before or behind others, whichever they are nearer than.
fn layClouds(color: vec4f, distance: f32, others: vec4f, othersAt: f32) -> CloudLayer {
  let front = select(color, others, othersAt < distance);
  let back = select(others, color, othersAt < distance);
  let opacity = 1.0 - color.a;
  let share = opacity / max(opacity + 1.0 - others.a, 1e-4);
  let at = select(mix(othersAt, distance, share), min(othersAt, distance), front.a < 0.5);
  // The passes that follow know no clouds beyond CLOUD_RANGE.
  return CloudLayer(vec4f(front.rgb + front.a * back.rgb, front.a * back.a), vec4f(min(at, CLOUD_RANGE - 1.0)));
}
