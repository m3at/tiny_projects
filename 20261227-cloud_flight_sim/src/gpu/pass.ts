import { createMemory } from './memory.ts';
import { type Binding, shake } from './reflect.ts';

/** Bindable resources, keyed by the WGSL variable name they bind to. */
export type Resources = Record<string, GPUBindingResource>;

const over = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } as const;
/** For premultiplied colours, which serves solid, translucent and glowing parts alike. */
export const OVER: GPUBlendState = { color: over, alpha: over };

const requested = new WeakMap<GPUDevice, Promise<void>[]>();

/** Resolves once every pipeline requested since the last call has compiled. */
export async function pipelinesReady(device: GPUDevice) {
  const own = requested.get(device);
  requested.delete(device);
  await Promise.all(own ?? []);
}

/** Work on pipelines in characters of shader code, which is about what the time to compile them follows. */
const efforts = new WeakMap<GPUDevice, { asked: number; done: number }>();
/** What even the smallest pipeline takes, in the same unit. */
const LEAST_EFFORT = 8000;

/** The effort that all pipelines requested so far take, and that of those which have compiled. */
export const effort = (device: GPUDevice) => efforts.get(device) ?? { asked: 0, done: 0 };

function counted<Pipeline>(device: GPUDevice, code: string, pipeline: Promise<Pipeline>) {
  const sum = effort(device);
  efforts.set(device, sum);
  const own = LEAST_EFFORT + code.length;
  sum.asked += own;
  void pipeline.then(
    () => {
      sum.done += own;
    },
    () => {},
  );
  return pipeline;
}

/** Resolves to `pipelines`, which have just been requested, once they have compiled. */
export async function compiled<T>(device: GPUDevice, pipelines: T) {
  await pipelinesReady(device);
  return pipelines;
}

/** Attachments of a pass that draws whole images anew. */
export const drawingTo = (
  views: readonly GPUTextureView[],
  clearValue?: GPUColor,
): GPURenderPassDescriptor => ({
  colorAttachments: views.map((view) => ({ view, clearValue, loadOp: 'clear', storeOp: 'store' })),
});

let era = 0;
/** Bytes that make a browser look for what is no longer in use. As nobody writes to them, they cost nothing. */
const LITTER = 64e6;

/**
 * Lets go of all bind groups after textures were destroyed. In Safari, those take up memory until the garbage
 * collector has found every bind group that they were in, which it is in no hurry to do.
 */
export function forgetGroups() {
  // The build would drop a buffer without any use.
  era += new ArrayBuffer(LITTER).byteLength;
}

/**
 * A pipeline that compiles in the background, together with its bind groups. Bindings are resolved
 * by name, so call sites never deal with binding indices.
 */
class Program<Pipeline extends GPUComputePipeline | GPURenderPipeline> {
  readonly #device: GPUDevice;
  readonly #bindings: Binding[];
  readonly #label: string;
  readonly #cache: { key: GPUBindingResource[]; group: GPUBindGroup }[] = [];
  #era = 0;
  #pipeline?: Pipeline;
  #layout?: GPUBindGroupLayout;

  constructor(device: GPUDevice, label: string, bindings: Binding[], pipeline: Promise<Pipeline>) {
    this.#device = device;
    this.#label = label;
    this.#bindings = bindings;
    const ready = pipeline.then((compiled) => {
      this.#pipeline = compiled;
      this.#layout = compiled.getBindGroupLayout(0);
    });
    requested.set(device, [...(requested.get(device) ?? []), ready]);
  }

  get pipeline(): Pipeline {
    if (!this.#pipeline) throw new Error(`${this.#label} is still compiling`);
    return this.#pipeline;
  }

  group(resources: Resources): GPUBindGroup {
    const key = this.#bindings.map(({ name }) => {
      const resource = resources[name];
      if (!resource) throw new Error(`${this.#label}: missing resource "${name}"`);
      return resource;
    });
    if (this.#era !== era) this.#cache.length = 0;
    this.#era = era;
    const hit = this.#cache.find((c) => c.key.every((r, i) => r === key[i]));
    if (hit) return hit.group;
    const group = this.#device.createBindGroup({
      label: this.#label,
      layout: this.#layout as GPUBindGroupLayout,
      entries: this.#bindings.map(({ binding }, i) => ({
        binding,
        resource: key[i] as GPUBindingResource,
      })),
    });
    // Enough for ping-ponged history, per-level and per-mip variants.
    this.#cache.unshift({ key, group });
    this.#cache.length = Math.min(this.#cache.length, 16);
    return group;
  }
}

const compute = (device: GPUDevice, { code }: { code: string }, entryPoint: string) =>
  counted(
    device,
    code,
    device.createComputePipelineAsync({
      label: entryPoint,
      layout: 'auto',
      compute: { module: device.createShaderModule({ code, label: entryPoint }), entryPoint },
    }),
  );

export class ComputeKernel {
  readonly #program: Program<GPUComputePipeline>;
  readonly #fixed: Resources;

  /** `shared` is a pipeline that has this kernel among others, with what those need bound. */
  constructor(
    device: GPUDevice,
    source: string,
    entryPoint: string,
    shared?: { bindings: Binding[]; pipeline: Promise<GPUComputePipeline>; fixed: Resources },
  ) {
    const own = shake(source, entryPoint);
    const { bindings, pipeline } = shared ?? {
      bindings: own.bindings,
      pipeline: compute(device, own, entryPoint),
    };
    this.#program = new Program(device, entryPoint, bindings, pipeline);
    const needed = new Set(own.bindings.map(({ name }) => name));
    this.#fixed = Object.fromEntries(
      Object.entries(shared?.fixed ?? {}).filter(([name]) => !needed.has(name)),
    );
  }

  dispatch(pass: GPUComputePassEncoder, resources: Resources, x: number, y = 1, z = 1) {
    pass.setPipeline(this.#program.pipeline);
    pass.setBindGroup(0, this.#program.group({ ...resources, ...this.#fixed }));
    pass.dispatchWorkgroups(x, y, z);
  }
}

/** Something to bind where a shader never looks. */
function placeholder(device: GPUDevice, type: string): GPUBindingResource {
  const [, storage, dimension, array, format] =
    type.match(/^texture_(storage_)?(\dd)(_array)?<(\w+)/) ?? [];
  if (type === 'sampler') return device.createSampler();
  if (!dimension) {
    const usage = type.startsWith('<uniform>') ? GPUBufferUsage.UNIFORM : GPUBufferUsage.STORAGE;
    return { buffer: device.createBuffer({ size: 4096, usage }) };
  }
  const texture = device.createTexture({
    size: [1, 1, 1],
    dimension: dimension as GPUTextureDimension,
    format: storage ? (format as GPUTextureFormat) : 'rgba8unorm',
    usage: storage ? GPUTextureUsage.STORAGE_BINDING : GPUTextureUsage.TEXTURE_BINDING,
  });
  return texture.createView(array ? { dimension: '2d-array' } : {});
}

const KERNEL = /@compute @workgroup_size\(8, ?8\)\s*fn (\w+)\(@builtin\(global_invocation_id\) ?/g;

/**
 * Several small kernels, all in groups of 8 by 8, as one pipeline. Most of what it takes Firefox to compile
 * one goes into the kinds of textures it uses, however little it does with them.
 */
export function computeKernels<Name extends string>(
  device: GPUDevice,
  source: string,
  names: readonly Name[],
): Record<Name, ComputeKernel> {
  const cases = names.map((name, i) => `case ${i}u: { ${name}(id); }`).join('\n');
  const joined = shake(
    `${source.replace(KERNEL, 'fn $1(')}
    var<uniform> chosenKernel: u32;
    @compute @workgroup_size(8, 8) fn runKernel(@builtin(global_invocation_id) id: vec3u) {
      switch chosenKernel { ${cases} default: {} }
    }`,
    'runKernel',
  );
  const pipeline = compute(device, joined, 'runKernel');
  const fixed = Object.fromEntries(
    joined.bindings.map(({ name, type }) => [name, placeholder(device, type)]),
  );
  return Object.fromEntries(
    names.map((name, i) => {
      const chosenKernel = createMemory(device, 4, GPUBufferUsage.UNIFORM);
      device.queue.writeBuffer(chosenKernel.buffer, 0, new Uint32Array([i]));
      const { bindings } = joined;
      const shared = { bindings, pipeline, fixed: { ...fixed, chosenKernel } };
      return [name, new ComputeKernel(device, source, name, shared)];
    }),
  ) as Record<Name, ComputeKernel>;
}

export type RasterOptions = {
  vertex?: string;
  fragment: string;
  targets: (GPUTextureFormat | GPUColorTargetState)[];
  buffers?: GPUVertexBufferLayout[];
  depthStencil?: GPUDepthStencilState;
  multisample?: GPUMultisampleState;
  primitive?: GPUPrimitiveState;
};

export class RasterPipeline {
  readonly #program: Program<GPURenderPipeline>;

  constructor(device: GPUDevice, source: string, options: RasterOptions) {
    const { vertex = 'fullscreen', fragment, targets, buffers, ...state } = options;
    const [v, f] = [shake(source, vertex), shake(source, fragment)];
    const stage = (entryPoint: string, { code }: { code: string }) => ({
      module: device.createShaderModule({ code, label: entryPoint }),
      entryPoint,
    });
    const bindings = new Map([...v.bindings, ...f.bindings].map((b) => [b.name, b]));
    this.#program = new Program(
      device,
      fragment,
      [...bindings.values()],
      counted(
        device,
        v.code + f.code,
        device.createRenderPipelineAsync({
          label: fragment,
          layout: 'auto',
          vertex: { ...stage(vertex, v), buffers },
          fragment: {
            ...stage(fragment, f),
            targets: targets.map((t) => (typeof t === 'string' ? { format: t } : t)),
          },
          ...state,
        }),
      ),
    );
  }

  bind(pass: GPURenderPassEncoder, resources: Resources) {
    pass.setPipeline(this.#program.pipeline);
    pass.setBindGroup(0, this.#program.group(resources));
  }

  /** Draws a fullscreen triangle. */
  blit(pass: GPURenderPassEncoder, resources: Resources) {
    this.bind(pass, resources);
    pass.draw(3);
  }
}
