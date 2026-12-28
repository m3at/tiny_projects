import { createMemory } from './memory.ts';

/** Names of what the GPU has yet to do, in order. */
const waiting: string[] = [];
const longest = { name: '', ms: 0 };
let last = '';
let finished = 0;

/** What the GPU is doing or did last, and what took it longest so far, which tells why a driver gave up. */
export const activity = () =>
  `${waiting[0] ?? last}, longest ${longest.name} ${longest.ms.toFixed()} ms`;

/** Submits work under a name for `activity`, which cannot be that of an entry point, as the build shortens those. */
export function submit(device: GPUDevice, encoder: GPUCommandEncoder, name: string) {
  const begun = performance.now();
  waiting.push(name);
  device.queue.submit([encoder.finish()]);
  const done = () => {
    const now = performance.now();
    const ms = now - Math.max(begun, finished);
    if (ms > longest.ms) Object.assign(longest, { name, ms });
    last = waiting.shift() ?? '';
    finished = now;
  };
  // A lost device may never tell.
  device.queue.onSubmittedWorkDone().then(done, () => {});
}

/** A part of a longer computation. */
export type Part = (pass: GPUComputePassEncoder) => void;

/** Computes something in parts that are submitted one by one, since drivers give up on work that takes seconds. */
export function bake(device: GPUDevice, name: string, parts: Part[]) {
  for (const record of parts) {
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    record(pass);
    pass.end();
    submit(device, encoder, name);
  }
}

/** Tells kernels that bake a part of a texture where that begins. */
export function startingAt(device: GPUDevice, x: number, y: number, z: number) {
  const bakeFrom = createMemory(device, 16, GPUBufferUsage.UNIFORM);
  device.queue.writeBuffer(bakeFrom.buffer, 0, new Uint32Array([x, y, z, 0]));
  return { bakeFrom };
}
