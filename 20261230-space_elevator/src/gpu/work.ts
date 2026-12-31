import { createMemory } from './memory.ts';

/** A part of a longer computation. */
export type Part = (pass: GPUComputePassEncoder) => void;

/** Computes something in parts that are submitted one by one, since drivers give up on work that takes seconds. */
export function bake(device: GPUDevice, name: string, parts: Part[]) {
  for (const record of parts) {
    const encoder = device.createCommandEncoder({ label: name });
    const pass = encoder.beginComputePass();
    record(pass);
    pass.end();
    device.queue.submit([encoder.finish()]);
  }
}

/** Tells kernels that bake a part of a texture where that begins. */
export function startingAt(device: GPUDevice, x: number, y: number, z: number) {
  const bakeFrom = createMemory(device, 16, GPUBufferUsage.UNIFORM);
  device.queue.writeBuffer(bakeFrom.buffer, 0, new Uint32Array([x, y, z, 0]));
  return { bakeFrom };
}
