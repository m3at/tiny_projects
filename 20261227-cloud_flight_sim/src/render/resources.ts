import { ComputeKernel, computeKernels, pipelinesReady } from '../gpu/pass.ts';
import { layersShader, volumesShader } from '../shaders/index.ts';

const NOISE_SIZE = 128;
const MIPS = 6;

export function createSamplers(device: GPUDevice) {
  const linear = { magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear' } as const;
  return {
    linearClamp: device.createSampler(linear),
    linearRepeat: device.createSampler({
      ...linear,
      addressModeU: 'repeat',
      addressModeV: 'repeat',
      addressModeW: 'repeat',
    }),
    wavesSampler: device.createSampler({
      ...linear,
      addressModeU: 'repeat',
      addressModeV: 'repeat',
      maxAnisotropy: 8,
    }),
  };
}

export type Samplers = ReturnType<typeof createSamplers>;

export const createVolumeKernels = (device: GPUDevice) =>
  computeKernels(device, volumesShader, [
    'transmittanceMain',
    'multiScatterMain',
    'skyViewMain',
    'aerialMain',
    'ambientMain',
    'bakeTiles',
    'downsampleTile',
    'generate',
    'lightMain',
    'bakeArches',
  ]);

export type VolumeKernels = ReturnType<typeof createVolumeKernels>;

export const createLayerKernels = (device: GPUDevice) => ({
  ...computeKernels(device, layersShader, [
    'initSpectrum',
    'initTail',
    'evolve',
    'waveMip',
    'measureTerrain',
    'downsampleGround',
  ]),
  // Firefox clears its workgroup memory in every kernel that shares its pipeline, which doubled their time.
  transformLines: new ComputeKernel(device, layersShader, 'transformLines'),
});

export type LayerKernels = ReturnType<typeof createLayerKernels>;

/**
 * Bakes the two tiling 128³ displacement volumes of noise.wgsl. `baked` resolves once that has been
 * submitted, which happens early so that the GPU works while the remaining pipelines compile.
 */
export function bakeNoise(
  device: GPUDevice,
  { linearRepeat }: Samplers,
  { bakeTiles, downsampleTile }: VolumeKernels,
) {
  const volume = (label: string) =>
    device.createTexture({
      label,
      dimension: '3d',
      size: [NOISE_SIZE, NOISE_SIZE, NOISE_SIZE],
      format: 'rgba8unorm',
      mipLevelCount: MIPS,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
  const shape = volume('shape noise');
  const detail = volume('detail noise');

  const submit = () => {
    const level = (tile: GPUTexture, baseMipLevel: number) =>
      tile.createView({ baseMipLevel, mipLevelCount: 1 });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    const n = NOISE_SIZE / 8;
    const all = { shapeOut: level(shape, 0), detailOut: level(detail, 0) };
    bakeTiles.dispatch(pass, all, n, n, NOISE_SIZE);
    for (const tile of [shape, detail]) {
      for (let i = 1; i < MIPS; i++) {
        const size = NOISE_SIZE / 2 ** i;
        const n = Math.ceil(size / 8);
        const ends = { tileFrom: level(tile, i - 1), detailOut: level(tile, i) };
        downsampleTile.dispatch(pass, { ...ends, linearRepeat }, n, n, size);
      }
    }
    pass.end();
    device.queue.submit([encoder.finish()]);
  };
  return {
    views: { shapeTile: shape.createView(), detailTile: detail.createView() },
    baked: pipelinesReady(device).then(submit),
  };
}
