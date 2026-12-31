import { createMemory } from './memory.ts';

/** Values for the fields of a uniform. What is left out keeps its previous value. */
type Numbers = Exclude<ArrayLike<number>, string>;
type Values = {
  [field: string]: number | Numbers | readonly (Values | Numbers)[] | Values | undefined;
};
type Value = Values[string] | ArrayLike<Value>;

/** How a WGSL type lies in memory, and how to put a value there. */
type Layout = {
  size: number;
  align: number;
  write: (view: DataView, at: number, value: Value) => void;
};

const SCALARS: Record<string, Layout> = {
  f: { size: 4, align: 4, write: (view, at, value) => view.setFloat32(at, value as number, true) },
  u: { size: 4, align: 4, write: (view, at, value) => view.setUint32(at, value as number, true) },
  i: { size: 4, align: 4, write: (view, at, value) => view.setInt32(at, value as number, true) },
};

const roundUp = (n: number, multiple: number) => Math.ceil(n / multiple) * multiple;

function repeat(element: Layout, count: number, stride: number): Layout['write'] {
  return (view, at, value) => {
    const values = value as ArrayLike<Value>;
    for (let i = 0; i < Math.min(count, values.length); i++) {
      element.write(view, at + i * stride, values[i]);
    }
  };
}

/** Covers the types that the uniforms of this app are made of. */
function layoutOf(type: string, code: string): Layout {
  const [, scalar] = type.match(/^([fui])32$/) ?? [];
  if (scalar) return SCALARS[scalar] as Layout;

  const [, components, kind] = type.match(/^vec([234])([fui])$/) ?? [];
  if (kind) {
    const count = Number(components);
    const write = repeat(SCALARS[kind] as Layout, count, 4);
    return { size: count * 4, align: count === 2 ? 8 : 16, write };
  }

  if (type === 'mat4x4f') return { size: 64, align: 16, write: repeat(SCALARS.f as Layout, 16, 4) };

  const [, inner, length = ''] = type.match(/^array<(.+),\s*(\w+)>$/) ?? [];
  if (inner) {
    const count = Number.parseInt(
      code.match(new RegExp(`const ${length}\\s*=\\s*(\\d+)`))?.[1] ?? length,
      10,
    );
    const element = layoutOf(inner, code);
    const stride = roundUp(element.size, element.align);
    return { size: stride * count, align: element.align, write: repeat(element, count, stride) };
  }

  const body = code.match(new RegExp(`struct ${type}\\s*{([^}]*)}`))?.[1];
  if (!body) throw new Error(`no layout for the WGSL type "${type}"`);
  const fields = new Map<string, { at: number; layout: Layout }>();
  let [end, align] = [0, 4];
  for (const [, name = '', of = ''] of body.matchAll(/(\w+)\s*:\s*((?:<[^>]*>|[^,<])+)/g)) {
    const layout = layoutOf(of.trim(), code);
    const at = roundUp(end, layout.align);
    fields.set(name, { at, layout });
    end = at + layout.size;
    align = Math.max(align, layout.align);
  }
  return {
    size: roundUp(end, align),
    align,
    write(view, start, values) {
      for (const [name, value] of Object.entries(values as Values)) {
        const field = fields.get(name);
        if (!field) throw new Error(`"${type}" has no field "${name}"`);
        if (value !== undefined) field.layout.write(view, start + field.at, value);
      }
    },
  };
}

/** Values for a uniform of the type `struct` in a WGSL module, whose fields are set by name. */
export function uniformData(module: string, struct: string) {
  const { size, write } = layoutOf(struct, module.replace(/\/\/.*$/gm, ''));
  const buffer = new ArrayBuffer(size);
  const view = new DataView(buffer);
  return { buffer, set: (values: Values) => write(view, 0, values) };
}

/** The same with memory on the GPU, where all fields end up together with those that changed. */
export class Uniform {
  readonly binding: GPUBufferBinding;
  readonly #device: GPUDevice;
  readonly #data;

  constructor(device: GPUDevice, module: string, struct: string) {
    this.#device = device;
    this.#data = uniformData(module, struct);
    this.binding = this.another();
  }

  /** More memory of this kind, which `set` can write to instead. */
  another(): GPUBufferBinding {
    return createMemory(this.#device, this.#data.buffer.byteLength, GPUBufferUsage.UNIFORM);
  }

  set(values: Values, { buffer } = this.binding) {
    this.#data.set(values);
    this.#device.queue.writeBuffer(buffer, 0, this.#data.buffer);
  }
}
