import type { Vec3 } from './linear/vec3.ts';

/** Format and samples of the pass that things are drawn in. Depth is reversed: 1 at the near plane, 0 at infinity. */
export const SCENE_FORMAT: GPUTextureFormat = 'rgba16float';
export const DEPTH_FORMAT: GPUTextureFormat = 'depth32float';
export const SAMPLES = 4;

/** A camera in the site frame: metres, +x east, +y up along the tether, +z south. */
export type View = {
  eye: Vec3;
  forward: Vec3;
  up: Vec3;
  /** Vertical field of view in radians. */
  fov: number;
};

/** Everything that decides what the image shows, apart from how it is exposed. */
export type World = {
  view: View;
  /** Whether the camera jumped since the last image, so that nothing from before applies. */
  cut: boolean;
  /** Seconds since the page began, for what moves at its own pace, and since the last image. */
  time: number;
  dt: number;
  /** Days since the midnight before departure (13 March 2076, local mean time). */
  days: number;
  /** The day on which the next scene begins, during the last seconds of one, to prepare for the cut. */
  soon?: number;
  sun: Vec3;
  moon: Vec3;
  /** Of the climber's cabin floor above the sea, in metres. */
  climber: number;
  /** Metres per second as shown, for wheels and for the ribbon that runs past. */
  climbSpeed: number;
  /** How far the petals are open, 0 to 1. */
  petals: number;
  /** What is felt as weight in the climber, in m/s². */
  weight: number;
  /** Angle of the pendulum in the cabin, in radians. */
  swing: number;
  /** Brightness of all lamps relative to their usual one. */
  lamps: number;
  /** Whether the camera is inside the cabin, and so looks through its glass. */
  inside: boolean;
  /** Altitude of a freight climber ahead, if there is one. */
  freight?: number;
};
