import { compiled, RasterPipeline, type Resources } from '../gpu/pass.ts';
import { SPLASH, splashShader, sprayShader } from '../shaders/index.ts';
import { OVERLAY } from './aircraft.ts';
import { SPRAY, type Trail, WASH_ALTITUDE } from './trail.ts';

/** Stretches of the trail that can be younger than the spray lasts. */
const STRETCHES = 90;

/** Draws the mist behind an aircraft that flies low over water. */
export class Spray {
  readonly #device: GPUDevice;
  #pipeline?: RasterPipeline;
  #splash?: RasterPipeline;
  /** Seconds since the aircraft was last low enough. */
  #since: number = SPRAY.seconds;

  constructor(device: GPUDevice) {
    this.#device = device;
  }

  /** For all but the first image. */
  async compile() {
    const pipelines = [
      [sprayShader, 'sprayVertex', 'sprayFragment'] as const,
      [splashShader, 'splashVertex', 'splashFragment'] as const,
    ].map(
      ([source, vertex, fragment]) =>
        new RasterPipeline(this.#device, source, {
          vertex,
          fragment,
          targets: OVERLAY.targets,
          multisample: OVERLAY.multisample,
          primitive: { topology: 'triangle-strip' },
          depthStencil: {
            format: OVERLAY.depth,
            depthWriteEnabled: false,
            depthCompare: 'greater',
          },
        }),
    );
    [this.#pipeline, this.#splash] = await compiled(this.#device, pipelines);
  }

  /** `altitude` is that of the aircraft. */
  draw(pass: GPURenderPassEncoder, resources: Resources, altitude: number, dt: number) {
    this.#since = altitude < WASH_ALTITUDE ? 0 : this.#since + dt;
    if (!this.#pipeline || this.#since >= SPRAY.seconds) return;
    this.#pipeline.bind(pass, resources);
    pass.draw(4, STRETCHES * SPRAY.puffs * 2);
  }

  /** Draws the water that a hull throws up, and what the tanks let go. */
  drawSplash(pass: GPURenderPassEncoder, resources: Resources, trail: Trail) {
    const { clots, lumps } = SPLASH;
    if (!this.#splash) return;
    const wet = trail.since(({ drip }) => drip > 0.03) < 3;
    const poured = trail.since(({ pour }) => pour > 0) < 8;
    if (!wet && !poured) return;
    this.#splash.bind(pass, resources);
    if (wet) pass.draw(4, clots);
    if (poured) pass.draw(4, lumps, 0, clots);
  }
}
