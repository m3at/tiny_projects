// Ground truth for the scattering network. `pickPoints` chooses points inside clouds with the
// probability that a camera ray would see them and records the network's inputs there;
// `tracePaths` measures the multiply scattered light by brute force.

struct Job {
  seed: u32,
  paths: u32,
}

struct Point {
  position: vec3f,
  valid: f32,
  dir: vec3f,
  footprint: f32,
}

struct Tally {
  sun: f32,
  up: f32,
  down: f32,
  paths: f32,
}

@group(0) @binding(80) var<uniform> job: Job;
@group(0) @binding(81) var<storage, read_write> points: array<Point>;
@group(0) @binding(82) var<storage, read_write> features: array<f32>;
@group(0) @binding(83) var<storage, read_write> tallies: array<Tally>;

const MAX_BOUNCES = 400;
// Past this many bounces the light has forgotten its direction, so the medium is replaced by
// its isotropic equivalent (similarity theory), which needs far fewer collisions.
const DIFFUSE_AFTER = 24;
const MEAN_COSINE = 0.77;

var<private> state: u32;

fn random() -> f32 {
  state = state * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return f32(((word >> 22u) ^ word) >> 8u) / 16777216.0;
}

fn seedRandom(a: u32, b: u32) {
  state = a * 1973u + b * 9277u + 26699u;
  for (var i = 0; i < 3; i++) { _ = random(); }
}

fn rotateTo(axis: vec3f, mu: f32, phi: f32) -> vec3f {
  let s = sqrt(max(1.0 - mu * mu, 0.0));
  let helper = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(axis.x) > 0.9);
  let t = normalize(cross(helper, axis));
  return normalize(axis * mu + (t * cos(phi) + cross(axis, t) * sin(phi)) * s);
}

fn sampleHenyeyGreenstein(g: f32) -> f32 {
  let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * random());
  return clamp((1.0 + g * g - s * s) / (2.0 * g), -1.0, 1.0);
}

/// Exact sampling of cloudPhase: Draine's function is a Henyey-Greenstein lobe times
/// (1 + a mu^2), which rejection handles.
fn samplePhase(dir: vec3f) -> vec3f {
  var mu = 0.0;
  if (random() < 0.2) {
    mu = sampleHenyeyGreenstein(0.9);
  } else {
    for (var i = 0; i < 64; i++) {
      mu = sampleHenyeyGreenstein(0.556);
      if (random() < (1.0 + 22.0 * mu * mu) / 23.0) { break; }
    }
  }
  return rotateTo(dir, mu, 2.0 * PI * random());
}

/// Advances to the next collision by delta tracking. Returns false if the ray leaves the clouds.
fn nextCollision(p: ptr<function, vec3f>, dir: vec3f, footprint: f32, thinning: f32) -> bool {
  let majorant = EXTINCTION * thinning;
  // Only a sampled flight may end in a collision, not a skip across a gap.
  var flown = false;
  for (var i = 0; i < 600; i++) {
    let q = *p;
    let height = altitudeAt(q) - CLOUD_FLOOR;
    if ((height > CLOUD_HEIGHT && dir.y >= 0.0) || (height < 0.0 && dir.y <= 0.0)) { return false; }
    if (max(abs(q.x), abs(q.z)) > CLOUD_RANGE) { return false; }
    let cloud = sampleCloud(toCloudSpace(q), clipLevel(q, 0.0), footprint);
    if (cloud.density <= 0.0) {
      *p = q + dir * max(cloud.gap, 2.0);
      flown = false;
      continue;
    }
    // One tentative flight per lookup; the density at its start decides whether it is real.
    if (flown && random() < cloud.density) { return true; }
    *p = q - dir * log(max(1.0 - random(), 1e-7)) / majorant;
    flown = true;
  }
  return false;
}

@compute @workgroup_size(64)
fn pickPoints(@builtin(global_invocation_id) id: vec3u) {
  seedRandom(id.x, job.seed);
  points[id.x].valid = 0.0;
  for (var attempt = 0; attempt < 24; attempt++) {
    let y = mix(-0.6, 0.6, random());
    let phi = 2.0 * PI * random();
    let s = sqrt(1.0 - y * y);
    let dir = vec3f(s * cos(phi), y, s * sin(phi));
    // Start some way along the ray so that nearby and distant clouds are both covered.
    var p = dir * 30000.0 * random() * random();
    let height = altitudeAt(p);
    if (height < 100.0 || height > CLOUD_CEILING + 400.0) { continue; }
    let footprint = length(p) * 0.0012;
    if (!nextCollision(&p, dir, footprint, 1.0)) { continue; }

    let c = toCloudSpace(p);
    let level = clipLevel(p, 0.0);
    let cloud = sampleCloud(c, level, footprint);
    let tauSun = sunOpticalDepth(c, level, footprint, random());
    let x = scatteringFeatures(c, level, dir, cloud, tauSun, sampleLight(c, level));
    for (var i = 0u; i < 24u; i++) { features[id.x * 24u + i] = x[i]; }
    points[id.x] = Point(p, 1.0, dir, footprint);
    tallies[id.x] = Tally(0.0, 0.0, 0.0, 0.0);
    return;
  }
}

@compute @workgroup_size(64)
fn tracePaths(@builtin(global_invocation_id) id: vec3u) {
  let point = points[id.x];
  if (point.valid == 0.0) { return; }
  seedRandom(id.x, job.seed);
  var tally = tallies[id.x];
  for (var path = 0u; path < job.paths; path++) {
    var p = point.position;
    var dir = samplePhase(point.dir);
    for (var bounce = 0; bounce < MAX_BOUNCES; bounce++) {
      let diffuse = bounce >= DIFFUSE_AFTER;
      let thinning = select(1.0, 1.0 - MEAN_COSINE, diffuse);
      if (!nextCollision(&p, dir, point.footprint, thinning)) {
        if (dir.y > 0.0) { tally.up += 1.0; } else { tally.down += 1.0; }
        break;
      }
      var shadow = p;
      if (!nextCollision(&shadow, frame.light, point.footprint, thinning)) {
        tally.sun += select(cloudPhase(dot(dir, frame.light)), 0.25 / PI, diffuse);
      }
      if (diffuse) {
        dir = rotateTo(vec3f(0.0, 1.0, 0.0), random() * 2.0 - 1.0, 2.0 * PI * random());
      } else {
        dir = samplePhase(dir);
      }
    }
    tally.paths += 1.0;
  }
  tallies[id.x] = tally;
}
