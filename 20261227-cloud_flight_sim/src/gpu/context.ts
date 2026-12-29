/** There is no WebGPU, or none for this graphics chip. */
export class GpuUnavailable extends Error {}

/** The GPU in use and the first thing that went wrong with it, for who has to find out why. */
export const report: string[] = [];

/** Acquires a device with the features the renderer relies on. */
export async function requestGpu(gpu: GPU | undefined = globalThis.navigator?.gpu) {
  const adapter = await gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new GpuUnavailable('no WebGPU adapter');

  const { vendor, architecture, description } = adapter.info ?? {};
  report.push([vendor, architecture, description].filter(Boolean).join(' '));
  const optional: GPUFeatureName[] = ['timestamp-query'];
  const device = await adapter.requestDevice({
    requiredFeatures: optional.filter((f) => adapter.features.has(f)),
  });
  device.addEventListener('uncapturederror', (e) => {
    const { message } = (e as GPUUncapturedErrorEvent).error;
    console.error(`[webgpu] ${message}`);
    if (report.length < 2) report.push(message);
  });
  return device;
}
