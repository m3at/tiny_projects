import { airShader } from '../earth/shaders.ts';
import { ComputeKernel, OVER, RasterPipeline } from '../gpu/pass.ts';
import frame from '../shaders/frame.wgsl?raw';
import surroundings from '../shaders/surroundings.wgsl?raw';
import { DEPTH_FORMAT, SAMPLES, SCENE_FORMAT } from '../world.ts';
import { VERTEX } from './asset.ts';
import light from './light.wgsl?raw';
import patterns from './patterns.wgsl?raw';
import petals from './petals.wgsl?raw';
import ribbon from './ribbon.wgsl?raw';
import room from './room.wgsl?raw';
import sea from './sea.wgsl?raw';
import solids from './solids.wgsl?raw';
import sparks from './sparks.wgsl?raw';
import surfaces from './surfaces.wgsl?raw';

export const SHADOW_FORMAT: GPUTextureFormat = 'depth32float';

const program = (...own: string[]) => [frame, airShader, surroundings, light, ...own].join('\n');

export function createPipelines(device: GPUDevice) {
  const built = program(room, patterns, surfaces, solids);
  const sails = program(petals);
  const blended = { format: SCENE_FORMAT, blend: OVER };

  /** `hides` is whether it hides what is drawn after it. */
  const drawn = (
    source: string,
    [vertex, fragment]: [string, string],
    target: GPUTextureFormat | GPUColorTargetState,
    hides: boolean,
    more: { buffers?: GPUVertexBufferLayout[]; primitive?: GPUPrimitiveState } = {},
  ) =>
    new RasterPipeline(device, source, {
      vertex,
      fragment,
      targets: [target],
      multisample: { count: SAMPLES },
      depthStencil: {
        format: DEPTH_FORMAT,
        depthCompare: 'greater-equal',
        depthWriteEnabled: hides,
      },
      ...more,
    });
  const cast = (source: string, vertex: string, buffers?: GPUVertexBufferLayout[]) =>
    new RasterPipeline(device, source, {
      vertex,
      fragment: 'shadowFragment',
      targets: [],
      buffers,
      depthStencil: { format: SHADOW_FORMAT, depthCompare: 'greater', depthWriteEnabled: true },
    });

  const modelled = { buffers: [VERTEX] };
  const strip = { primitive: { topology: 'triangle-strip' } } as const;
  return {
    solid: drawn(built, ['solidVertex', 'solidFragment'], SCENE_FORMAT, true, modelled),
    mirrored: drawn(built, ['solidVertex', 'mirroredFragment'], blended, true, modelled),
    glass: drawn(built, ['solidVertex', 'glassFragment'], blended, false, modelled),
    film: drawn(sails, ['petalVertex', 'filmFragment'], SCENE_FORMAT, true),
    bars: drawn(sails, ['petalVertex', 'barFragment'], blended, true),
    ribbon: drawn(program(ribbon), ['ribbonVertex', 'ribbonFragment'], blended, false, strip),
    sea: drawn(program(sea), ['seaVertex', 'seaFragment'], blended, false, strip),
    sparks: drawn(program(sparks), ['sparkVertex', 'sparkFragment'], blended, false, strip),
    solidShadow: cast(built, 'solidShadowVertex', modelled.buffers),
    petalShadow: cast(sails, 'petalShadowVertex'),
    light: new ComputeKernel(device, built, 'lightThings'),
  };
}
