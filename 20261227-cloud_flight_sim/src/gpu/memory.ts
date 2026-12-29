/** Memory for shaders that the CPU can write as well, ready to be bound. */
export const createMemory = (device: GPUDevice, size: number, usage: number) => ({
  buffer: device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST }),
});

/** A texture that kernels write and other shaders sample. */
export const createStorageTexture = (
  device: GPUDevice,
  size: readonly number[],
  options: Partial<GPUTextureDescriptor> = {},
) =>
  device.createTexture({
    size: [...size],
    format: 'rgba16float',
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    ...options,
  });

export const createVolume = (
  device: GPUDevice,
  size: readonly number[],
  format: GPUTextureFormat = 'rgba16float',
) => createStorageTexture(device, size, { dimension: '3d', format }).createView();

/** One view for each mip level of a texture with layers. */
export const mipsOf = (texture: GPUTexture) =>
  Array.from({ length: texture.mipLevelCount }, (_, baseMipLevel) =>
    texture.createView({ dimension: '2d-array', baseMipLevel, mipLevelCount: 1 }),
  );
