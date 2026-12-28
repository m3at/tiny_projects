/**
 * Path-traces training data for the scattering network, reusing the app's own cloud field.
 *
 *   node --import ./tools/raw-loader.ts tools/train/dataset.ts [--scenes 120] [--paths 64]
 *
 * Writes data/scattering.f32: rows of 24 features, multiply scattered sunlight, sky share and
 * scene index.
 */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';
import { create, globals as dawnGlobals } from 'webgpu';
import { requestGpu } from '../../src/gpu/context.ts';
import { uniformData } from '../../src/gpu/layout.ts';
import { ComputeKernel, pipelinesReady } from '../../src/gpu/pass.ts';
import { Profiler } from '../../src/gpu/profiler.ts';
import { networkWgsl } from '../../src/model/network.ts';
import { WORLD_WRAP } from '../../src/render/clipmap.ts';
import { CloudField } from '../../src/render/cloud-field.ts';
import { createSamplers, createVolumeKernels } from '../../src/render/resources.ts';
import { frameShader, scatteringShader } from '../../src/shaders/index.ts';

Object.assign(globalThis, dawnGlobals);

const { values } = parseArgs({
  options: {
    scenes: { type: 'string', default: '120' },
    paths: { type: 'string', default: '64' },
  },
});
const SCENES = Number(values.scenes);
const PATHS = Number(values.paths);
const PATHS_PER_DISPATCH = 8;
const POINTS = 4096;
const FEATURES = 24;

// Dawn crashes if its instance is collected while the device is in use, so keep it reachable.
const navigator = { gpu: create([]) };
Object.assign(globalThis, { dawn: navigator });
const device = await requestGpu(navigator.gpu);
const samplers = createSamplers(device);
const profiler = new Profiler(device);
const frame = uniformData(frameShader, 'frame');
const uniform = (size: number) =>
  device.createBuffer({ size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
const storage = (size: number) =>
  device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });

const frameBuffer = uniform(frame.buffer.byteLength);
const jobBuffer = uniform(16);
const buffers = {
  points: storage(POINTS * 32),
  features: storage(POINTS * FEATURES * 4),
  tallies: storage(POINTS * 16),
};
const globals = { ...samplers, frame: { buffer: frameBuffer } };
const clouds = new CloudField(device, samplers, createVolumeKernels(device));
const code = `${scatteringShader(networkWgsl(null))}\n${readFileSync(new URL('./path_trace.wgsl', import.meta.url), 'utf8')}`;
const pick = new ComputeKernel(device, code, 'pickPoints');
const trace = new ComputeKernel(device, code, 'tracePaths');
await Promise.all([pipelinesReady(device), clouds.baked]);
const resources = {
  ...globals,
  ...clouds.views,
  job: { buffer: jobBuffer },
  points: { buffer: buffers.points },
  features: { buffer: buffers.features },
  tallies: { buffer: buffers.tallies },
};

// Deterministic scene parameters, so a dataset can be reproduced.
let seed = 1;
function random() {
  seed = (seed * 48271) % 2147483647;
  return seed / 2147483647;
}

async function read(buffer: GPUBuffer): Promise<Float32Array> {
  const staging = device.createBuffer({
    size: buffer.size,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, staging, 0, buffer.size);
  device.queue.submit([encoder.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const copy = new Float32Array(staging.getMappedRange().slice(0));
  staging.destroy();
  return copy;
}

function compute(kernel: ComputeKernel, jobSeed: number) {
  device.queue.writeBuffer(jobBuffer, 0, new Uint32Array([jobSeed, PATHS_PER_DISPATCH, 0, 0]));
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  kernel.dispatch(pass, resources, POINTS / 64);
  pass.end();
  device.queue.submit([encoder.finish()]);
}

const rows: number[] = [];
const started = performance.now();
for (let scene = 0; scene < SCENES; scene++) {
  const x = (random() - 0.5) * 400_000;
  const z = (random() - 0.5) * 400_000;
  const height = Math.asin(0.03 + 0.97 * random() ** 1.3);
  const azimuth = random() * 2 * Math.PI;
  frame.set({
    altitude: 200 + 4600 * random(),
    coverage: 0.45 + 0.45 * random(),
    storm: random() < 0.5 ? 0 : random(),
    light: [
      Math.cos(height) * Math.sin(azimuth),
      Math.sin(height),
      Math.cos(height) * Math.cos(azimuth),
    ],
    cloudCamera: [x % WORLD_WRAP, z % WORLD_WRAP],
    // Far from the great storm.
    tempest: [1e8, 1e8, 0, 0],
  });
  device.queue.writeBuffer(frameBuffer, 0, frame.buffer);
  clouds.invalidate();
  const encoder = device.createCommandEncoder();
  clouds.update(encoder, globals, x, z, profiler, true);
  device.queue.submit([encoder.finish()]);

  compute(pick, scene * 1000 + 1);
  for (let i = 0; i < PATHS / PATHS_PER_DISPATCH; i++) {
    compute(trace, scene * 1000 + 2 + i);
    // Short submissions keep the desktop responsive.
    await device.queue.onSubmittedWorkDone();
  }
  const [points, features, tallies] = await Promise.all([
    read(buffers.points),
    read(buffers.features),
    read(buffers.tallies),
  ]);
  let kept = 0;
  let mean = 0;
  let lost = 0;
  for (let i = 0; i < POINTS; i++) {
    const [sun = 0, up = 0, down = 0, paths = 0] = tallies.subarray(i * 4, i * 4 + 4);
    if (points[i * 8 + 3] !== 1 || up + down === 0) continue;
    rows.push(...features.subarray(i * FEATURES, (i + 1) * FEATURES));
    rows.push(sun / paths, up / (up + down), scene);
    kept++;
    mean += sun / paths;
    lost += 1 - (up + down) / paths;
  }
  if (scene % 8 === 0) {
    const elapsed = ((performance.now() - started) / 1000).toFixed(1);
    console.log(
      `scene ${scene}: ${kept} points, mean sun ${(mean / kept).toFixed(4)}, ` +
        `${((100 * lost) / kept).toFixed(2)}% paths truncated, ${elapsed}s`,
    );
  }
}
mkdirSync('data', { recursive: true });
writeFileSync('data/scattering.f32', new Float32Array(rows));
console.log(`${rows.length / (FEATURES + 3)} rows`);
process.exit();
