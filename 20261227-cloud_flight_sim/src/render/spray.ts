import { pipelinesReady, RasterPipeline, type Resources } from '../gpu/pass.ts';
import { sprayShader } from '../shaders/index.ts';
import { OVERLAY } from './aircraft.ts';
import { SPRAY, WASH_ALTITUDE } from './trail.ts';

/** Stretches of the trail that can be younger than the spray lasts. */
const STRETCHES = 90;

/** Draws the mist behind an aircraft that flies low over water. */
export class Spray {
  readonly #device: GPUDevice;
  #pipeline?: RasterPipeline;
  /** Seconds since the aircraft was last low enough. */
  #since: number = SPRAY.seconds;

  constructor(device: GPUDevice) {
    this.#device = device;
  }

  /** For all but the first image. */
  async compile() {
    const pipeline = new RasterPipeline(this.#device, sprayShader, {
      vertex: 'sprayVertex',
      fragment: 'sprayFragment',
      targets: OVERLAY.targets,
      multisample: OVERLAY.multisample,
      primitive: { topology: 'triangle-strip' },
      depthStencil: { format: OVERLAY.depth, depthWriteEnabled: false, depthCompare: 'greater' },
    });
    await pipelinesReady(this.#device);
    this.#pipeline = pipeline;
  }

  /** `altitude` is that of the aircraft. */
  draw(pass: GPURenderPassEncoder, resources: Resources, altitude: number, dt: number) {
    this.#since = altitude < WASH_ALTITUDE ? 0 : this.#since + dt;
    if (!this.#pipeline || this.#since >= SPRAY.seconds) return;
    this.#pipeline.bind(pass, resources);
    pass.draw(4, STRETCHES * SPRAY.puffs * 2);
  }
}
