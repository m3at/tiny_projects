import { Material } from '../render/aircraft-mesh.ts';
import { WORLD_WRAP } from '../render/clipmap.ts';
import { WAVE_LENGTHS } from '../render/ocean.ts';
import {
  BROADLEAVES,
  CLEARINGS,
  firstInstance,
  GRID,
  PLANTED,
  SETTLE,
  SHADOWS,
} from '../render/planting.ts';
import { DETAIL, FADE, GlowKind } from '../render/population.ts';
import { BOLT_SEGMENTS, MAX_SHAFTS } from '../render/storm.ts';
import { SPOUTS } from '../render/tempest.ts';
import {
  SPRAY,
  TRAIL_PIECES,
  TRAIL_POINTS,
  WAKE,
  WAKE_LIFE,
  WAKE_REACH,
  WASH_ALTITUDE,
} from '../render/trail.ts';
import { Substance } from '../render/world-mesh.ts';
import { MODELS } from '../sim/airframe.ts';

const u32 = (value: number) => `${value}u`;
const f32 = (value: number) => (Number.isInteger(value) ? `${value}.0` : `${value}`);
const array = (values: string[]) => `array(${values.join(', ')})`;
const kinds = (names: Record<string, number>) =>
  Object.fromEntries(Object.entries(names).map(([name, id]) => [name.toUpperCase(), u32(id)]));

const values: Record<string, string | number> = {
  WAVE_LENGTHS: array(WAVE_LENGTHS.map(f32)),

  TRAIL_POINTS: u32(TRAIL_POINTS),
  TRAIL_PIECES: u32(TRAIL_PIECES),
  WASH_ALTITUDE: f32(WASH_ALTITUDE),
  WAKE_POINTS: u32(WAKE.points),
  WAKE_RUNS: u32(WAKE.runs),
  WAKE_RUN: u32(WAKE.run),
  WAKE_LIFE: f32(WAKE_LIFE),
  WAKE_REACH: f32(WAKE_REACH),
  SPRAY_SECONDS: f32(SPRAY.seconds),
  SPRAY_SPACING: f32(SPRAY.spacing),
  SPRAY_PUFFS: u32(SPRAY.puffs),

  MAX_SHAFTS: u32(MAX_SHAFTS),
  BOLT_SEGMENTS: u32(BOLT_SEGMENTS),
  MAX_SPOUTS: u32(SPOUTS.length),

  TREE_CELL: GRID.cell,
  WRAP_CELLS: WORLD_WRAP / GRID.cell,
  RING_CELLS: GRID.size,
  TREE_RINGS: u32(GRID.rings),
  SETTLE,
  CLEARINGS,
  DETAIL: array(DETAIL.map(f32)),
  FADE,
  TREE_DRAWS: u32(BROADLEAVES),
  SHADOW_DRAWS: u32(SHADOWS),
  FIRST_INSTANCE: array(firstInstance.map(u32)),
  CAPACITY: array(PLANTED.map(([, , capacity]) => u32(capacity))),

  ...Object.fromEntries(MODELS.map((name, i) => [`MODEL_${name.toUpperCase()}`, u32(i)])),
  ...kinds(Material),
  ...kinds(GlowKind),
  ...kinds(Substance),
};

/** What scripts and shaders have to agree on, as WGSL. The build works it into the shaders, and leaves little of it. */
export const constants = Object.entries(values)
  .map(([name, value]) => `const ${name} = ${value};`)
  .join('\n');
