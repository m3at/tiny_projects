import { uniformData } from '../gpu/layout.ts';
import {
  ComputeKernel,
  OVER,
  pipelinesReady,
  type RasterOptions,
  RasterPipeline,
  type Resources,
} from '../gpu/pass.ts';
import type { Profiler } from '../gpu/profiler.ts';
import type { Affine } from '../linear/affine.ts';
import * as affine from '../linear/affine.ts';
import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { ramp } from '../math.ts';
import { aircraftShader, contrailShader, reflectionsShader } from '../shaders/index.ts';
import type { AircraftModel } from '../sim/airframe.ts';
import { buildJet, CONE, flameBounds, NOZZLE, VAPOUR } from './aircraft-jet.ts';
import {
  type AircraftMesh,
  type Deflection,
  deflect,
  Material,
  VERTEX_FLOATS,
} from './aircraft-mesh.ts';
import { buildPropeller } from './aircraft-propeller.ts';
import { TRAIL_PIECES, TRAIL_POINTS } from './trail.ts';

export type AircraftPose = {
  model: AircraftModel;
  /** Position relative to the camera, in metres. */
  offset: Vec3;
  right: Vec3;
  up: Vec3;
  forward: Vec3;
  /** Propeller angle in radians. */
  spin: number;
  visible: boolean;
  /** Reheat in [0, 1]; the propeller aircraft ignores it. */
  afterburner: number;
  /** Stick and rudder in [-1, 1], signed like the pilot's inputs. */
  controls: Deflection;
  /** Load factor in g, which condenses vapour over the wings. */
  load: number;
};

/** Size of the panorama that the skin mirrors. Eight rows are rendered per frame. */
const PANORAMA = [192, 64] as const;
/** Seconds it takes to get wet inside a cloud, and to dry again. */
const WET = { soak: 2, dry: 14 };
const SAMPLES = 4;
const HDR: GPUTextureFormat = 'rgba16float';
const DEPTH: GPUTextureFormat = 'depth32float';
/** Load factors at which vapour starts and is fully developed. */
const VAPOUR_LOAD = { from: 3.5, to: 7.5 };
/** Speeds in m/s between which the vapour cone builds up, and between which it is shed again. */
const CONE_SPEED = { build: [283, 300], shed: [308, 326] } as const;

/** What else is drawn into the aircraft's pass has to agree on this. */
export const OVERLAY = {
  targets: [{ format: HDR, blend: OVER }],
  depth: DEPTH,
  multisample: { count: SAMPLES },
};
/** Two vertices per step along a strand. */
const STRAND_VERTICES = ((TRAIL_POINTS - 1) * TRAIL_PIECES + 1) * 2;

/** How the triangles of a mesh are drawn, whatever they stand for. */
const SURFACE = {
  vertex: 'aircraftVertex',
  buffers: [
    {
      arrayStride: VERTEX_FLOATS * 4,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x4' },
      ],
    },
  ],
  multisample: OVERLAY.multisample,
  primitive: { cullMode: 'back' },
} satisfies Partial<RasterOptions>;

const BUILDERS: Record<AircraftModel, () => AircraftMesh> = {
  propeller: buildPropeller,
  jet: buildJet,
};

const shader = [
  ...Object.entries(Material).map(([name, id]) => `const ${name.toUpperCase()} = ${id}u;`),
  aircraftShader,
].join('\n');

type Model = AircraftMesh & { vertexBuffer: GPUBuffer; indexBuffer: GPUBuffer };

/** Draws the aircraft over the finished scene with hardware multisampling. */
export class AircraftRenderer {
  readonly views: Resources;
  readonly #device: GPUDevice;
  readonly #models = new Map<AircraftModel, Model>();
  readonly #uniform;
  readonly #uniformBuffer: GPUBuffer;
  readonly #backdrop: RasterPipeline;
  readonly #pipeline: RasterPipeline;
  #glass?: RasterPipeline;
  #reflect?: ComputeKernel;
  #volumes?: RasterPipeline;
  #contrails?: RasterPipeline;
  #model: Model;
  #wet = 0;
  #layers: AircraftMesh['layers'] = [];

  constructor(device: GPUDevice) {
    this.#device = device;
    this.#model = this.#load('propeller');
    // Building a mesh takes long enough to be felt when switching aircraft in flight.
    requestIdleCallback(() => this.#load('jet'));
    this.#uniform = uniformData(shader, 'aircraft');
    this.#uniformBuffer = device.createBuffer({
      size: this.#uniform.buffer.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const reflections = device.createTexture({
      label: 'reflections',
      size: [...PANORAMA],
      format: HDR,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.views = {
      aircraft: { buffer: this.#uniformBuffer },
      reflections: reflections.createView(),
    };

    this.#backdrop = new RasterPipeline(device, shader, {
      fragment: 'sceneBackdrop',
      targets: [HDR],
      multisample: OVERLAY.multisample,
      depthStencil: { format: DEPTH, depthWriteEnabled: false, depthCompare: 'always' },
    });
    this.#pipeline = new RasterPipeline(device, shader, {
      ...SURFACE,
      // Without blending, the GPU shades only what ends up visible.
      targets: [HDR],
      fragment: 'aircraftFragment',
      depthStencil: { format: DEPTH, depthWriteEnabled: true, depthCompare: 'greater' },
    });
  }

  /** For all but the first image. */
  async compile() {
    const glass = new RasterPipeline(this.#device, shader, {
      ...SURFACE,
      targets: OVERLAY.targets,
      fragment: 'aircraftFragment',
      depthStencil: { format: DEPTH, depthWriteEnabled: true, depthCompare: 'greater' },
    });
    const volumes = new RasterPipeline(this.#device, shader, {
      ...SURFACE,
      targets: OVERLAY.targets,
      fragment: 'volumeFragment',
      depthStencil: { format: DEPTH, depthWriteEnabled: false, depthCompare: 'greater' },
    });
    const reflect = new ComputeKernel(this.#device, reflectionsShader, 'reflectionsMain');
    const contrails = new RasterPipeline(this.#device, contrailShader, {
      vertex: 'contrailVertex',
      fragment: 'contrailFragment',
      targets: OVERLAY.targets,
      multisample: OVERLAY.multisample,
      primitive: { topology: 'triangle-strip' },
      depthStencil: { format: DEPTH, depthWriteEnabled: false, depthCompare: 'greater' },
    });
    await pipelinesReady(this.#device);
    this.#glass = glass;
    this.#volumes = volumes;
    this.#reflect = reflect;
    this.#contrails = contrails;
  }

  /** Multisampled attachments for a given output size; their contents never leave tile memory. */
  createAttachments(size: [number, number]) {
    const make = (format: GPUTextureFormat) =>
      this.#device.createTexture({
        size,
        format,
        sampleCount: SAMPLES,
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
    return { color: make(HDR), depth: make(DEPTH) };
  }

  /** Refreshes a part of the panorama, or all of it at once. */
  reflect(encoder: GPUCommandEncoder, world: Resources, whole: boolean, profiler: Profiler) {
    if (!this.#reflect) return;
    const pass = encoder.beginComputePass(profiler.mark('aircraft'));
    const { reflections } = this.views as { reflections: GPUTextureView };
    const [width, height] = PANORAMA;
    const rows = whole ? height / 8 : 1;
    this.#reflect.dispatch(pass, { ...world, reflectionsOut: reflections }, width / 8, rows);
    pass.end();
  }

  /** `speed` is in m/s, `cloud` the density of the cloud around the aircraft. */
  setPose(pose: AircraftPose, speed: number, cloud: number, output: [number, number], dt: number) {
    this.#model = this.#load(pose.model);
    const { hinges, casters, hulls, layers } = this.#model;
    const { right, up, forward, offset } = pose;
    const airframe: Affine = [right, up, vec3.negate(forward), offset];
    const vapour = ramp(VAPOUR_LOAD.from, VAPOUR_LOAD.to, pose.load);
    const jet = pose.model === 'jet';
    const afterburner = jet ? pose.afterburner : 0;
    const { build, shed } = CONE_SPEED;
    const cone = jet ? ramp(...build, speed) * (1 - ramp(...shed, speed)) : 0;
    const soaking = Math.min(cloud * 6, 1);
    this.#wet +=
      (soaking - this.#wet) * (1 - Math.exp(-dt / (soaking > this.#wet ? WET.soak : WET.dry)));
    this.#uniform.set({
      parts: [
        airframe,
        ...hinges.map((h) => affine.multiply(airframe, deflect(h, pose.controls))),
      ].map(affine.columns),
      casters: casters.map(({ root, span, rootChord, tipChord }) => ({
        root,
        rootChord,
        span,
        tipChord,
      })),
      casterCount: casters.length,
      hulls,
      hullCount: hulls.length,
      wet: this.#wet,
      volumes: [flameBounds(afterburner), VAPOUR, CONE],
      nozzle: [...NOZZLE.centre, NOZZLE.radius],
      output,
      spin: pose.spin,
      afterburner,
      vapour,
      cone,
      jet: jet ? 1 : 0,
      cloud,
    });
    this.#device.queue.writeBuffer(this.#uniformBuffer, 0, this.#uniform.buffer);

    // Nearer layers have to come later.
    const strength: Partial<Record<number, number>> = {
      [Material.Flame]: afterburner,
      [Material.Vapour]: vapour + cone,
    };
    const distance = ({ centre }: AircraftMesh['layers'][number]) =>
      vec3.length(affine.transform(airframe, centre));
    this.#layers = layers
      .filter(({ kind }) => (strength[kind] ?? 1) > 0)
      .sort((a, b) => distance(b) - distance(a));
  }

  /** Draws the scene that everything else goes over. */
  drawBackdrop(pass: GPURenderPassEncoder, resources: Resources) {
    this.#backdrop.blit(pass, resources);
  }

  /** Draws the solid parts of the aircraft and its contrails. */
  draw(pass: GPURenderPassEncoder, resources: Resources, visible: boolean) {
    const { vertexBuffer, indexBuffer, opaqueCount } = this.#model;
    pass.setVertexBuffer(0, vertexBuffer);
    pass.setIndexBuffer(indexBuffer, 'uint32');
    if (visible) {
      this.#pipeline.bind(pass, resources);
      pass.drawIndexed(opaqueCount);
    }
    if (this.#contrails) {
      this.#contrails.bind(pass, resources);
      // Two wingtips and two engines along the path, then the three blades of the propeller.
      pass.draw(STRAND_VERTICES, this.#model === this.#models.get('jet') ? 4 : 7);
    }
  }

  /** Comes after everything else in the pass, since glass writes depth. */
  drawTranslucent(pass: GPURenderPassEncoder, resources: Resources) {
    const { vertexBuffer, indexBuffer } = this.#model;
    pass.setVertexBuffer(0, vertexBuffer);
    pass.setIndexBuffer(indexBuffer, 'uint32');
    for (const { kind, count, first } of this.#layers) {
      const volume = kind === Material.Flame || kind === Material.Vapour;
      const pipeline = volume ? this.#volumes : this.#glass;
      if (!pipeline) continue;
      pipeline.bind(pass, resources);
      pass.drawIndexed(count, 1, first);
    }
  }

  #load(name: AircraftModel): Model {
    const loaded = this.#models.get(name);
    if (loaded) return loaded;
    const mesh = BUILDERS[name]();
    const upload = (data: AircraftMesh['vertices'] | AircraftMesh['indices'], usage: number) => {
      const buffer = this.#device.createBuffer({
        size: data.byteLength,
        usage: usage | GPUBufferUsage.COPY_DST,
      });
      this.#device.queue.writeBuffer(buffer, 0, data);
      return buffer;
    };
    const model = {
      ...mesh,
      vertexBuffer: upload(mesh.vertices, GPUBufferUsage.VERTEX),
      indexBuffer: upload(mesh.indices, GPUBufferUsage.INDEX),
    };
    this.#models.set(name, model);
    return model;
  }
}
