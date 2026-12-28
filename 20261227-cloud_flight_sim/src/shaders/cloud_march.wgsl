// Low-resolution ray march through the cloud field. cloud_resolve.wgsl turns successive jittered
// frames of this into a full-resolution image.

@group(0) @binding(40) var surfaceDistance: texture_2d<f32>;
@group(0) @binding(41) var<storage, read> ambient: Ambient;
@group(0) @binding(45) var<storage, read> cloudBounds: array<Bounds>;

// Rays stop once less than this gets through.
const MIN_TRANSMITTANCE = 0.06;

/// Clears a cloud sample at the displaced point `c` within the tunnel and packs it along the wall.
/// Also returns how light the wall is. Real light evens out deep inside a cloud, where nothing would
/// tell the tunnel from fog, so creases and the side away from the sun are darkened by hand.
fn carve(cloud: ptr<function, CloudSample>, c: vec3f, wash: Wash) -> f32 {
  let fray = textureSampleLevel(detailTile, linearRepeat, c / 128.0, 0.0).rg - vec2f(0.5, 0.6);
  let wall = wash.wall + 26.0 * fray.x + 10.0 * fray.y;
  let outside = smoothstep(-2.0, 6.0, wall);
  let rim = wash.strength * exp(-max(wall, 0.0) / 12.0);
  (*cloud).density *= (1.0 - wash.strength * (1.0 - outside)) * (1.0 + 1.6 * rim * outside);
  (*cloud).depth = min((*cloud).depth, mix((*cloud).depth, max(wall, 0.0), wash.strength));
  return mix(1.0, clamp(0.8 - 3.5 * fray.x + 0.35 * wash.facing, 0.25, 1.6), rim);
}

@fragment
fn marchClouds(in: FullscreenVarying) -> CloudLayer {
  let uv = in.uv + frame.cloudJitter / frame.cloudSize;
  let dir = viewRay(uv);
  let clear = CloudLayer(vec4f(0.0, 0.0, 0.0, 1.0), vec4f(CLOUD_RANGE));

  let layer = cloudLayer(dir);
  var t = layer.x;
  let surface = textureLoad(surfaceDistance, vec2u(clamp(uv, vec2f(0.0), vec2f(0.9999)) * frame.size), 0).r;
  let end = min(layer.y, surface);
  if (t >= end) { return clear; }

  let noise = dither(floor(in.position.xy), frame.index);
  let block = vec2u(in.position.xy) / BLOCK;
  let bounds = cloudBounds[block.y * ((u32(frame.cloudSize.x) + BLOCK - 1u) / BLOCK) + block.x];
  // The part of the ray that is searched for clouds.
  var stretch = vec2f(-1.0);
  let mu = dot(dir, frame.light);
  let phase = cloudPhase(mu);
  // Light that a few bounces have hardly turned gets through more cloud and makes its edges blaze.
  let lining = 2.5 * henyeyGreenstein(mu, 0.8);
  let reach = bounds.wake;
  let lamp = vec3f(1.0, 0.36, 0.12) * trail[0].afterburner * mix(25.0, 130.0, smoothstep(0.0, 0.3, frame.sun.y)) * (1.0 - frame.night)
    + aircraftGlow(strobe()) * 0.04;

  var through = 1.0;
  var light = vec3f(0.0);
  var distance = 0.0;
  var weight = 0.0;
  var first = true;
  var steps = 0;
  var lit = vec3f(0.0);
  var refresh = true;
  while (through >= MIN_TRANSMITTANCE) {
    // Every ray first looks for its next sample inside a cloud, so that neighbours, which the GPU
    // runs in lockstep, then shade theirs together.
    var c: vec3f;
    var level: u32;
    var footprint: f32;
    var cloud: CloudSample;
    var wash: Wash;
    var relit: f32;
    for (; steps < 200; steps++) {
      let stirred = t > reach.near && t < reach.far;
      if (t >= stretch.y && !stirred) {
        stretch = nextStretch(bounds.empty, t);
        // The wake displaces the clouds it passes, so look there in any case.
        if (t <= reach.near && reach.near < stretch.x) { stretch = vec2f(reach.near); }
        t = stretch.x;
      }
      if (t >= end) { break; }
      let p = dir * t;
      c = toCloudSpace(p);
      level = clipLevel(p, noise);
      footprint = t * frame.pixelAngle;
      wash = Wash();
      relit = 1.0;
      if (stirred) {
        wash = washAt(p, reach.segments);
        // No fraying reaches this far into the tunnel.
        if (wash.wall < -11.0 && wash.strength == 1.0) {
          t += noise - wash.wall - 7.0;
          first = true;
          continue;
        }
        c += wash.shift;
      }
      cloud = sampleCloud(c, level, footprint);
      if (wash.strength > 0.0 && cloud.density > 0.001) { relit = carve(&cloud, c, wash); }
      if (cloud.density > 0.001) { break; }
      // Those that keep grazing clouds take ever wider steps, but not where a skipped billow would show.
      let stride = cloud.gap * clamp(f32(steps) / 24.0, 1.0, 1.0 + 0.3 * footprint) + 4.0 + 3.5 * footprint;
      // The wall of the tunnel rushes by too fast to average anything but precise steps.
      t += mix(stride, max(cloud.gap, 3.5 + noise + footprint), wash.strength);
      first = true;
    }
    if (steps >= 200 || t >= end) { break; }
    steps++;
    // Up close, real clouds are but fog. Give them a surface to fly past.
    let crispness = 1.0 + 1.8 * falloff(0.05, 1.2, footprint);
    // By moonlight there is less contrast to resolve.
    var stride = (10.0 / crispness + footprint * 2.6) * (1.0 + 2.5 * (1.0 - through)) * (1.0 + 0.4 * frame.night);
    if (first) {
      // Randomise the phase of the march within each cloud to trade banding for noise, though less
      // in the tunnel, which rushes by too fast to average much of it out.
      stride *= mix(0.3 + noise, 0.45 + 0.3 * noise, wash.strength);
      first = false;
      refresh = true;
    }
    let stepThrough = exp(-cloud.density * crispness * EXTINCTION * stride);

    // Light varies slowly enough within a cloud for two samples to share it, except in the tunnel.
    if (refresh) {
      var tauSun = sunOpticalDepth(c, level, footprint, noise);
      tauSun = max(tauSun - wash.sunward * EXTINCTION * 0.8, vec2f(0.0));
      let bounced = multipleScattering(c, level, dir, cloud, tauSun, sampleLight(c, level));
      // The network evens out what the averages it sees do not resolve. Eye and film exaggerate it instead:
      // sides that billows turn away from the sun, and the creases between them. Deep inside, light evens out.
      let facing = mix(1.1 / ((1.0 + 0.16 * tauSun.y) * (1.0 + 0.012 * tauSun.x)), 0.9, smoothstep(50.0, 150.0, cloud.depth));
      let fold = clamp(1.0 + 1.1 * cloud.relief.x + 0.6 * cloud.relief.y + (crispness - 1.0) * (cloud.relief.y - 0.35), 0.4, 1.15);
      // Clouds hide some of the sky from each other, and their light is less blue.
      var skylight = 0.7 * mix(ambient.ground, ambient.sky, bounced.sky);
      skylight = mix(skylight, vec3f(luminance(skylight)), 0.2 * crispness);
      lit = directLight(c.y + CLOUD_FLOOR) * (phase * exp(-tauSun.x) + lining * exp(-0.16 * tauSun.x) + bounced.sun * facing) + skylight;
      lit *= fold;
    }
    refresh = !refresh || wash.strength > 0.0;
    var source = lit;

    if (frame.flash.w > 0.0) {
      // From within, folds glow and bulges stand out dark.
      source += flashAt(dir * t) * max(1.0 - 1.3 * cloud.relief.x - 0.7 * cloud.relief.y, 0.2);
    }

    if (lamp.r > 0.01 && (t < reach.far || t < 300.0 * frame.night)) {
      // The afterburner and the strobes light the cloud around them.
      let away = dir * t - (trail[0].position + normalize(wake.path[1].xyz - wake.path[0].xyz + vec3f(0.0, 0.0, 1e-4)) * 10.0);
      source += lamp * exp(-length(away) / 45.0 * frame.night) / (30.0 + dot(away, away));
    }

    let absorbed = through * (1.0 - stepThrough);
    light += absorbed * source * relit;
    distance += absorbed * t;
    weight += absorbed;
    through *= stepThrough;
    t += stride;
  }
  if (weight <= 0.0) { return clear; }
  distance /= weight;
  if (through < MIN_TRANSMITTANCE) {
    // Whatever the ray would still have met is taken to look like the rest.
    light /= 1.0 - through;
    through = 0.0;
  }

  let haze = aerialPerspective(uv, distance);
  let fade = falloff(CLOUD_RANGE * 0.75, CLOUD_RANGE, distance);
  let opacity = (1.0 - through) * fade;
  return CloudLayer(vec4f((light * haze.a + haze.rgb * (1.0 - through)) * fade, 1.0 - opacity), vec4f(distance));
}
