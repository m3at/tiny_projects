import { clamp } from '../math.ts';
import type { Quality } from '../render/quality.ts';

/** Frames in a row with too much GPU time that call for less work, and how many ahead a rise is foreseen. */
const FRAMES = 6;
const AHEAD = 10;
/** One step up. Larger ones could be seen, and what a small one costs is easy to foresee. */
const STEP = 1.05;
/** Seconds after a change until the measured time tells its effect. */
const SETTLE = 0.4;
/** Seconds between steps up. */
const PAUSE = { afterStep: 1, afterLoad: 2, afterLateness: 20 };
/** A step up that has to be taken back within so many seconds was a mistake. */
const PROOF = 12;

/** Seconds over which late frames are counted. */
const WINDOW = 4;
/** Seconds after which the eye misses a frame. Two refreshes at 90 Hz or three at 120 Hz are longer. */
const LATE = 0.021;
/** Longer still means that the page was hidden or the machine asleep. */
const GAP = 0.25;
/** Share of late frames that calls for less work. */
const TOLERATED = 0.02;
/** Share that is no accident, and that of a screen that does not refresh any sooner. */
const MANY = 0.2;
const ALL = 0.9;
/** Seconds between frames above which it is not a browser that saves power. */
const SLOW = 0.04;
/** What less resolution has to bring the time between frames down to, as a share, to be of any use. */
const USEFUL = 0.93;
const LOWEST = 0.6;
/** Shares of the normal resolution at which the density of what is made of triangles falls, and is restored. */
const COARSE = [0.8, 0.95] as const;

/**
 * Chooses the internal resolution, so that no frame is missed. GPU time tells early when a view gets too
 * demanding. But it does not include what other programs ask of the GPU, so frames that arrive late count,
 * too. And a GPU with time to spare slows its clock, so easy frames take longer than they need to. Where that
 * leaves nothing to learn from GPU time, or it is unknown, only late frames count. Browsers that save power
 * show 30 frames per second at any resolution, so what does not help is taken back.
 */
export class AutoDetail {
  scale: number;
  /** Whether to draw what is made of triangles with fewer pixels, too. It does not depend on `scale`. */
  coarse = false;
  /** Even at the lowest resolution, many frames are late. */
  exhausted = false;
  readonly #normal: number;
  readonly #budget: Quality['budget'];
  #ms = 0;
  /** Frames in a row that took too long. */
  #high = 0;
  /** Seconds since the last change, and since the last one upwards. */
  #since = 0;
  #sinceStep = Number.POSITIVE_INFINITY;
  /** Seconds to go before the next step up, and how much longer than usual they get after mistakes. */
  #rest = 0;
  #caution = 1;
  #window = { time: 0, frames: 0, late: 0 };
  #wasLate = false;
  /** Seconds after which a frame is late on this screen. */
  #limit = LATE;
  /** Seconds between frames, and what they were at the normal resolution when that got too much. */
  #interval = 0;
  #first = 0;
  /** Share of the frames that were late. */
  #share = 0;

  constructor(scale: number, budget: Quality['budget']) {
    this.#budget = budget;
    this.scale = scale;
    this.#normal = scale;
  }

  /**
   * Counts a frame that came `seconds` after the last one, and the GPU time `ms` of recent ones, or 0 if
   * that is unknown. Returns whether `scale` changed, which stays below `highest`.
   */
  update(seconds: number, ms: number, highest: number): boolean {
    if (seconds > GAP) {
      this.#window = { time: 0, frames: 0, late: 0 };
      this.#high = 0;
      return false;
    }
    this.#since += seconds;
    this.#sinceStep += seconds;
    this.#rest -= seconds;
    const soon = ms + Math.max(ms - (this.#ms || ms), 0) * AHEAD;
    this.#ms = ms;
    const { high, aim } = this.#budget;
    this.#high = soon > high ? this.#high + 1 : 0;
    const blind = ms === 0 || high === Number.POSITIVE_INFINITY;

    const before = this.scale;
    if (this.#isLate(seconds, blind)) {
      this.#catchUp();
    } else if (this.#high >= FRAMES && this.#since > SETTLE) {
      this.#lower(clamp(Math.sqrt(aim / soon), 0.9, 0.97), PAUSE.afterLoad);
    } else if (this.#rest <= 0 && this.#hasRoom(ms)) {
      this.scale = Math.min(before * STEP, before < this.#normal ? this.#normal : highest);
      this.#sinceStep = 0;
      // Late frames take a while to tell.
      this.#rest = blind ? 2 * WINDOW : PAUSE.afterStep;
    }
    this.scale = Math.min(this.scale, highest);
    if (this.scale === before) return false;
    this.coarse = this.scale < this.#normal * COARSE[this.coarse ? 1 : 0];
    this.#since = 0;
    this.#high = 0;
    return true;
  }

  /** One bad moment may be anything, such as another program starting. Two in a row are not, nor is a very bad one. */
  #isLate(seconds: number, blind: boolean) {
    const count = this.#window;
    count.time += seconds;
    count.frames++;
    if (seconds > this.#limit) count.late++;
    if (count.time < WINDOW) return false;
    this.#interval = count.time / count.frames;
    this.#share = count.late / count.frames;
    if (this.#interval < LATE) this.#limit = LATE;
    const late = this.#share > TOLERATED;
    const again = late && (this.#wasLate || (blind && this.#share > MANY));
    this.#wasLate = late;
    this.#window = { time: 0, frames: 0, late: 0 };
    return again;
  }

  /** Lowers the resolution because of late frames, as far as that helps. */
  #catchUp() {
    const all = this.#share > ALL;
    if (this.scale >= this.#normal) this.#first = this.#interval;
    if (this.scale > LOWEST) {
      this.#lower(all ? 0.75 : 0.88, PAUSE.afterLateness);
    } else if (all && this.#interval < SLOW && this.#interval > this.#first * USEFUL) {
      this.#limit = this.#interval * 1.25;
      this.scale = this.#normal;
    } else {
      this.exhausted = this.#share > MANY;
    }
  }

  #hasRoom(ms: number) {
    const { aim, idle } = this.#budget;
    if (this.scale >= this.#normal) return ms > 0 && ms < idle;
    return ms * STEP * STEP < aim;
  }

  #lower(factor: number, pause: number) {
    this.scale = Math.max(this.scale * factor, LOWEST);
    if (this.#sinceStep < PROOF) {
      // Trying the same again and again would be as noticeable as the late frames.
      this.#caution = Math.min(this.#caution * 2, 16);
      this.#sinceStep = Number.POSITIVE_INFINITY;
    } else if (this.#since > PROOF) {
      this.#caution = 1;
    }
    this.#rest = pause * this.#caution;
  }
}
