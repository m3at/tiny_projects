import type { Vec3 } from '../linear/vec3.ts';
import { ramp } from '../math.ts';

/** Share of the nights with noctilucent clouds, which show at dusk and before dawn, and with an aurora. */
const NOCTILUCENT = 0.22;
const AURORA = 0.12;

/** Decides anew each day which rare sights the next night has. */
export class RareSights {
  noctilucent = false;
  aurora = false;
  #decided = false;

  /** Their strengths. */
  uniforms(sun: Vec3): [number, number] {
    const height = sun[1];
    if (height > 0) {
      this.#decided = false;
      return [0, 0];
    }
    if (!this.#decided) {
      this.#decided = true;
      this.noctilucent = Math.random() < NOCTILUCENT;
      this.aurora = Math.random() < AURORA;
    }
    return [
      this.noctilucent ? ramp(-0.06, -0.12, height) : 0,
      this.aurora ? ramp(-0.12, -0.22, height) : 0,
    ];
  }

  /** Settles what the present night has. */
  show(noctilucent: boolean, aurora: boolean) {
    this.#decided = true;
    this.noctilucent = noctilucent;
    this.aurora = aurora;
  }
}
