const SIZE = 256;

/** Random numbers for `noise3` in light.wgsl: green has those of red, 37 to the right and 17 down. */
export function createNoiseMap(device: GPUDevice) {
  let state = 1;
  const random = Uint8Array.from({ length: SIZE * SIZE }, () => {
    state = Math.imul(state ^ (state >>> 15), 0x2c1b3c6d) + 0x9e3779b9;
    return (state ^ (state >>> 13)) & 255;
  });
  const at = (x: number, y: number) => random[(y % SIZE) * SIZE + (x % SIZE)] as number;
  const texels = Uint8Array.from({ length: SIZE * SIZE * 2 }, (_, i) => {
    const [x, y] = [(i >> 1) % SIZE, Math.floor((i >> 1) / SIZE)];
    return i % 2 ? at(x + 37, y + 17) : at(x, y);
  });
  const texture = device.createTexture({
    size: [SIZE, SIZE],
    format: 'rg8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture({ texture }, texels, { bytesPerRow: SIZE * 2 }, [SIZE, SIZE]);
  return texture.createView();
}
