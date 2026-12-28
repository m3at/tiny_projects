import { MAX_STROKES, type Pen, type Spot, STROKE_FLOATS } from '../cockpit/pen.ts';
import { DIALS } from '../cockpit/trainer.ts';
import { uniformData } from '../gpu/layout.ts';
import { OVER, pipelinesReady, RasterPipeline, type Resources } from '../gpu/pass.ts';
import type { Vec3 } from '../linear/vec3.ts';
import { hudShader, panelShader } from '../shaders/index.ts';

/** What the pilot has in front of them. The fields after `pen` are those of cockpit.wgsl. */
export type CockpitImage = {
  display: 'glass' | 'panel';
  pen: Pen;
  origin: Spot;
  scale: number;
  ink: readonly number[];
  warning: readonly number[];
  time: number;
  disturbance: number;
  sun: Vec3;
  up: Vec3;
  side: Vec3;
  sunlight: readonly number[];
  skylight: readonly number[];
  power: number;
  lamps: readonly number[];
  tangent: number;
  viewRight: Vec3;
  viewUp: Vec3;
  viewForward: Vec3;
};

type Pipelines = Record<
  CockpitImage['display'],
  { back: RasterPipeline; strokes: RasterPipeline; front?: RasterPipeline }
>;

/** Draws the display of an aircraft over the finished image. */
export class CockpitRenderer {
  readonly #device: GPUDevice;
  readonly #format: GPUTextureFormat;
  readonly #uniform;
  readonly #uniformBuffer: GPUBuffer;
  readonly #strokes: GPUBuffer;
  readonly #resources: Resources;
  #pipelines?: Pipelines;

  constructor(device: GPUDevice, format: GPUTextureFormat) {
    this.#device = device;
    this.#format = format;
    this.#uniform = uniformData(hudShader, 'cockpit');
    this.#uniformBuffer = device.createBuffer({
      size: this.#uniform.buffer.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.#strokes = device.createBuffer({
      size: MAX_STROKES * STROKE_FLOATS * 4,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.#resources = { cockpit: { buffer: this.#uniformBuffer } };
  }

  /** For all but the first image. */
  async compile() {
    const pipeline = (
      code: string,
      vertex: string,
      fragment: string,
      buffers: GPUVertexBufferLayout[] = [],
    ) =>
      new RasterPipeline(this.#device, code, {
        targets: [{ format: this.#format, blend: OVER }],
        primitive: { topology: 'triangle-strip' },
        vertex,
        fragment,
        buffers,
      });
    const strokes: GPUVertexBufferLayout = {
      arrayStride: STROKE_FLOATS * 4,
      stepMode: 'instance',
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x4' },
        { shaderLocation: 1, offset: 16, format: 'float32x4' },
      ],
    };
    const pipelines: Pipelines = {
      glass: {
        back: pipeline(hudShader, 'fullView', 'glassFragment'),
        strokes: pipeline(hudShader, 'beamVertex', 'beamFragment', [strokes]),
      },
      panel: {
        back: pipeline(panelShader, 'fullView', 'panelFragment'),
        strokes: pipeline(panelShader, 'paintVertex', 'paintFragment', [strokes]),
        front: pipeline(panelShader, 'coverVertex', 'coverFragment'),
      },
    };
    await pipelinesReady(this.#device);
    this.#pipelines = pipelines;
  }

  draw(
    pass: GPURenderPassEncoder,
    [width, height]: readonly [number, number],
    { display, pen, ...look }: CockpitImage,
  ) {
    if (!this.#pipelines) return;
    const { back, strokes, front } = this.#pipelines[display];
    const { count, raised } = pen;
    this.#uniform.set({
      ...look,
      aspect: width / height,
      pixel: 2 / height,
      strokes: Math.max(count, 1),
    });
    const { queue } = this.#device;
    queue.writeBuffer(this.#uniformBuffer, 0, this.#uniform.buffer);
    queue.writeBuffer(this.#strokes, 0, pen.strokes, 0, count * STROKE_FLOATS);
    back.bind(pass, this.#resources);
    pass.draw(3);
    strokes.bind(pass, this.#resources);
    pass.setVertexBuffer(0, this.#strokes);
    if (raised > 0) pass.draw(4, raised);
    // Vertices from 4 on make the second image: a reflection, or a shadow.
    pass.draw(4, count - raised, 4, raised);
    pass.draw(4, count - raised, 0, raised);
    if (front) {
      front.bind(pass, this.#resources);
      pass.draw(4, Object.keys(DIALS).length);
    }
  }
}
