/** Tree models with the most instances that the grid in scatter.wgsl can yield of each, then those that cast
 * their shadows, for which the next coarser version is good enough. */
export const PLANTED = [
  ['palm', 0, 3000],
  ['palm', 1, 9000],
  ['palm', 2, 14000],
  ['tree', 0, 3000],
  ['tree', 1, 9000],
  ['tree', 2, 9000],
  ['tree', 3, 14000],
  ['palm', 1, 3000],
  ['palm', 2, 9000],
  ['tree', 1, 3000],
  ['tree', 2, 9000],
] as const;
export const BROADLEAVES = 3;
export const SHADOWS = 7;
/**
 * Trees stand on a grid of `cell` metres, which divides WORLD_WRAP. Of the `rings` around the camera, which
 * are `size` cells wide, each has cells twice as wide as the last. One tile of cells is planted at once.
 */
export const GRID = { cell: 10.24, size: 160, rings: 4, tile: 8 } as const;
export const CLEARINGS = 4;
/** Marks, in place of a ring, a group of things to be set on the ground. */
export const SETTLE = -1;

/** Where the instances of each begin, and how many there are of all. */
export const [firstInstance, TREES] = PLANTED.reduce<[number[], number]>(
  ([first, sum], [, , capacity]) => [[...first, sum], sum + capacity],
  [[], 0],
);
