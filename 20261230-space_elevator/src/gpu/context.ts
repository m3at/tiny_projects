/** There is no WebGPU, or none for this graphics chip. */
export class GpuUnavailable extends Error {}

/** Acquires a device with the features the renderer relies on. */
export async function requestGpu(gpu: GPU | undefined = globalThis.navigator?.gpu) {
  const adapter = await gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new GpuUnavailable('no WebGPU adapter');

  const optional: GPUFeatureName[] = ['timestamp-query'];
  const device = await adapter.requestDevice({
    requiredFeatures: optional.filter((f) => adapter.features.has(f)),
  });
  device.addEventListener('uncapturederror', (e) => {
    console.error(`[webgpu] ${(e as GPUUncapturedErrorEvent).error.message}`);
  });
  return device;
}
