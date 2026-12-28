/** What a page asks of the GPU. Densities are pixels per CSS pixel. */
export type Quality = {
  /**
   * Highest densities: of the screen, of what is made of triangles, of that when time is short, and of the scene
   * behind it when there is time to spare.
   */
  density: { screen: number; solid: number; coarse: number; scene: number };
  /**
   * GPU time per frame in ms above which frames may soon be missed at 60 Hz, what to aim for then, and what
   * leaves room for more than the normal density.
   */
  budget: { high: number; aim: number; idle: number };
  /** Refreshes of the screen that come sooner than this after a frame, in ms, pass without one. */
  pause: number;
  /** Texels of the haze across, down and into the view. */
  haze: readonly [number, number, number];
  /** How many times longer what changes slowly may take: the light in the clouds, and the sky. */
  patience: 1 | 2;
  /**
   * Whether the flight begins before what is not in view then has compiled, which goes on in the background. In
   * Firefox that would hold up frames.
   */
  early: boolean;
  /** What to go on with after the graphics device was lost, which phones do when it has too much to do. */
  lighter?: Quality;
};

export const DESKTOP: Quality = {
  density: { screen: 4, solid: 4, coarse: 1.4, scene: 4 },
  budget: { high: 13.5, aim: 12, idle: 6.5 },
  pause: 0,
  haze: [128, 80, 64],
  patience: 1,
  early: false,
};

/** For phones of about a third of the speed of an Apple M3, held closer than a laptop. */
const PHONE: Quality = {
  // Three pixels per CSS pixel are more than the eye tells apart, and cost twice as much as two.
  density: { screen: 2, solid: 1.5, coarse: 1.25, scene: 1.4 },
  // A phone slows its GPU down until a frame takes most of the time there is, so only late frames tell of too
  // much work.
  budget: { high: Number.POSITIVE_INFINITY, aim: Number.POSITIVE_INFINITY, idle: 6.5 },
  // Every other refresh at 120 Hz, which halves the heat, but all of them at 90 Hz.
  pause: 10,
  haze: [96, 48, 48],
  patience: 2,
  early: true,
};
export const MOBILE: Quality = {
  ...PHONE,
  lighter: { ...PHONE, density: { screen: 1.25, solid: 1, coarse: 1, scene: 0.7 } },
};
