import type { Resources } from '../gpu/pass.ts';
import type { Profiler } from '../gpu/profiler.ts';
import type { VolumeKernels } from './resources.ts';

const AERIAL_SIZE = [128, 80, 64] as const;
/** One slice for the sun and one for the moon. */
const SKY_SIZE = [192, 128, 2] as const;

/** Precomputed atmospheric scattering: static LUTs when the air changes, view-dependent ones every frame. */
export class Atmosphere {
  readonly views: Resources;
  readonly #kernels: VolumeKernels;
  /** Ozone that the static tables were computed for. */
  #ozone = -1;

  constructor(device: GPUDevice, kernels: VolumeKernels) {
    this.#kernels = kernels;
    const lut = (label: string, size: number[]) =>
      device
        .createTexture({
          label,
          size,
          dimension: '3d',
          format: 'rgba16float',
          usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
        })
        .createView();
    this.views = {
      transmittanceLut: lut('transmittance', [256, 64]),
      multiScatterLut: lut('multi-scattering', [32, 32]),
      skyViewLut: lut('sky view', [...SKY_SIZE]),
      aerialLut: lut('aerial perspective', [...AERIAL_SIZE]),
      ambient: { buffer: device.createBuffer({ size: 32, usage: GPUBufferUsage.STORAGE }) },
    };
  }

  update(
    encoder: GPUCommandEncoder,
    globals: Resources,
    clouds: Resources,
    { moonlit, ozone, reset }: { moonlit: boolean; ozone: number; reset: boolean },
    profiler: Profiler,
  ) {
    const v = this.views as Record<string, GPUBindingResource>;
    const all = { ...globals, ...clouds, ...v };
    const pass = encoder.beginComputePass(profiler.mark('atmosphere'));
    const lut = (name: string) => ({ ...all, volumeOut: v[name] as GPUBindingResource });
    if (ozone !== this.#ozone) {
      this.#ozone = ozone;
      this.#kernels.transmittanceMain.dispatch(pass, lut('transmittanceLut'), 32, 8);
      this.#kernels.multiScatterMain.dispatch(pass, lut('multiScatterLut'), 4, 4);
    }
    this.#kernels.skyViewMain.dispatch(
      pass,
      lut('skyViewLut'),
      SKY_SIZE[0] / 8,
      SKY_SIZE[1] / 8,
      // By moonlight the two take turns.
      moonlit && reset ? 2 : 1,
    );
    this.#kernels.ambientMain.dispatch(
      pass,
      { ...all, ambientOut: v.ambient as GPUBindingResource },
      1,
    );
    this.#kernels.aerialMain.dispatch(
      pass,
      lut('aerialLut'),
      AERIAL_SIZE[0] / 8,
      AERIAL_SIZE[1] / 8,
    );
    pass.end();
  }
}
