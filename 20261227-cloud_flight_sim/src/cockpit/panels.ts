import type { Panel } from './dials.ts';
import type { Pen } from './pen.ts';
import type { Readings } from './readings.ts';
import { drawScooper, DIALS as SCOOPER_DIALS, LAMPS as SCOOPER_LAMPS } from './scooper.ts';
import { drawSeaplane, DIALS as SEAPLANE_DIALS, LAMPS as SEAPLANE_LAMPS } from './seaplane.ts';
import { DIALS, drawTrainer, LAMPS } from './trainer.ts';

type Drawn = Panel & { draw: (pen: Pen, readings: Readings) => void };

/** The instrument panels, by aircraft. Each has a shader of its own, panel_*.wgsl. */
export const PANELS = {
  propeller: { dials: Object.values(DIALS), lamps: LAMPS, draw: drawTrainer },
  seaplane: { dials: Object.values(SEAPLANE_DIALS), lamps: SEAPLANE_LAMPS, draw: drawSeaplane },
  scooper: { dials: Object.values(SCOOPER_DIALS), lamps: SCOOPER_LAMPS, draw: drawScooper },
} satisfies Record<string, Drawn>;
export type PanelName = keyof typeof PANELS;
