/** There is no usable WebGPU adapter. */
export class GpuUnavailable extends Error {}

/** Acquires a device with the features the renderer relies on. */
export async function requestGpu(gpu: GPU | undefined = globalThis.navigator?.gpu) {
  const adapter = await gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new GpuUnavailable('no WebGPU adapter');

  const required: GPUFeatureName[] = ['float32-filterable'];
  const optional: GPUFeatureName[] = ['timestamp-query'];
  const device = await adapter.requestDevice({
    requiredFeatures: [...required, ...optional.filter((f) => adapter.features.has(f))],
    requiredLimits: { maxSampledTexturesPerShaderStage: 24 },
  });
  device.addEventListener('uncapturederror', (e) => {
    console.error(`[webgpu] ${(e as GPUUncapturedErrorEvent).error.message}`);
  });
  return device;
}
