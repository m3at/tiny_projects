import { clamp } from '../math.ts';
import type { Controls } from '../sim/control.ts';

/** Seconds from one press to the next that make a double tap. */
const DOUBLE_TAP = 0.35;
/** Share of the lever's travel per second. */
const PACE = 0.5;

/**
 * The lever between idle and full power. Tapping "faster" twice lights the afterburner, or puts it
 * out again; "slower" puts it out too.
 */
export class Throttle {
  #sinceTap = Number.POSITIVE_INFINITY;
  #before = false;

  /** The lever only moves in flight. */
  update(
    controls: Controls,
    { faster, slower }: { faster: boolean; slower: boolean },
    { flying, hasAfterburner }: { flying: boolean; hasAfterburner: boolean },
    dt: number,
  ) {
    const tapped = faster && !this.#before;
    this.#before = faster;
    this.#sinceTap += dt;
    if (slower || !flying) this.#sinceTap = Number.POSITIVE_INFINITY;
    if (!flying) return;
    if (tapped && !slower) {
      const twice = this.#sinceTap < DOUBLE_TAP;
      this.#sinceTap = twice ? Number.POSITIVE_INFINITY : 0;
      if (twice) controls.afterburner = !controls.afterburner;
    }
    if (slower || !hasAfterburner) controls.afterburner = false;
    const change = Number(faster) - Number(slower);
    controls.throttle = controls.afterburner
      ? 1
      : clamp(controls.throttle + change * dt * PACE, 0, 1);
    // The airbrake follows once the engine idles.
    controls.brake = change < 0 ? Math.max(1 - controls.throttle * 5, 0) : 0;
  }
}
