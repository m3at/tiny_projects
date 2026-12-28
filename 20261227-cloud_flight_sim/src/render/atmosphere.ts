import { createMemory, createVolume } from '../gpu/memory.ts';
import type { Resources } from '../gpu/pass.ts';
import type { Recorder } from '../gpu/recorder.ts';
import type { Quality } from './quality.ts';
import type { VolumeKernels } from './resources.ts';

/** One slice for the sun and one for the moon. */
const SKY_SIZE = [192, 128, 2] as const;

/**
 * Precomputed atmospheric scattering: static LUTs when the air changes, the haze every frame, and the
 * sky as often as the quality asks for.
 */
export class Atmosphere {
  readonly views: Resources;
  readonly #kernels: VolumeKernels;
  readonly #quality: Quality;
  /** Ozone that the static tables were computed for. */
  #ozone = -1;

  constructor(device: GPUDevice, kernels: VolumeKernels, quality: Quality) {
    this.#kernels = kernels;
    this.#quality = quality;
    this.views = {
      transmittanceLut: createVolume(device, [256, 64]),
      multiScatterLut: createVolume(device, [32, 32]),
      skyViewLut: createVolume(device, SKY_SIZE),
      aerialLut: createVolume(device, quality.haze),
      ambient: createMemory(device, 32, GPUBufferUsage.STORAGE),
    };
  }

  update(
    recorder: Recorder,
    globals: Resources,
    clouds: Resources,
    {
      moonlit,
      ozone,
      index,
      reset,
    }: Record<'moonlit' | 'reset', boolean> & Record<'ozone' | 'index', number>,
  ) {
    const v = this.views as Record<string, GPUBindingResource>;
    const all = { ...globals, ...clouds, ...v };
    const pass = recorder.compute('sky light');
    const lut = (name: string) => ({ ...all, volumeOut: v[name] as GPUBindingResource });
    if (ozone !== this.#ozone) {
      this.#ozone = ozone;
      this.#kernels.transmittanceMain.dispatch(pass, lut('transmittanceLut'), 32, 8);
      this.#kernels.multiScatterMain.dispatch(pass, lut('multiScatterLut'), 4, 4);
    }
    const { haze, patience } = this.#quality;
    // At night, the two slices take turns, so frames count in pairs.
    if (reset || index % (2 * patience) < 2) {
      this.#kernels.skyViewMain.dispatch(
        pass,
        lut('skyViewLut'),
        SKY_SIZE[0] / 8,
        SKY_SIZE[1] / 8,
        moonlit && reset ? 2 : 1,
      );
    }
    this.#kernels.ambientMain.dispatch(
      pass,
      { ...all, ambientOut: v.ambient as GPUBindingResource },
      1,
    );
    this.#kernels.aerialMain.dispatch(pass, lut('aerialLut'), haze[0] / 8, haze[1] / 8);
    pass.end();
  }
}
