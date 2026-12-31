import { weight } from './earth.ts';

/** Metres. */
const LENGTH = 0.55;
const AT_SEA = { angle: 0.15, weight: weight(0) };
/** Below that, in m/s², nothing pulls it back any more within the time that anyone watches. */
const ADRIFT = 0.004;

/** The pendulum in the cabin, whose swing gets slower and wider as weight fades. */
export class Pendulum {
  #phase = 0;
  angle = 0;

  /** Moves on, and tells whether it just passed its lowest point. */
  advance(dt: number, felt: number) {
    const pull = Math.max(Math.abs(felt), ADRIFT);
    const before = Math.sin(this.#phase);
    this.#phase += Math.min(dt, 0.1) * Math.sqrt(pull / LENGTH);
    // Energy divided by frequency stays the same while weight changes slowly.
    const widest = AT_SEA.angle * (AT_SEA.weight / pull) ** 0.25;
    this.angle = widest * Math.sin(this.#phase);
    return before * Math.sin(this.#phase) < 0;
  }
}
