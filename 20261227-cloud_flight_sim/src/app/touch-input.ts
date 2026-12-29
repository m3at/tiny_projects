import { clamp } from '../math.ts';
import type { Airframe } from '../sim/airframe.ts';
import type { Controls } from '../sim/control.ts';
import type { Aircraft } from '../sim/flight.ts';
import type { Command } from './input.ts';
import { steer } from './steering.ts';
import { moveLever } from './throttle.ts';
import { element } from './ui.ts';

/** CSS pixels from the middle of the stick to full deflection, and how far a thumb goes before the stick follows. */
const TRAVEL = 52;
const LEASH = 88;
/** CSS pixels that the knob moves, which stays within its ring. */
const THROW = 42;
/** CSS pixels from the middle of a button within which a thumb that slid still holds it. */
const REACH = 46;
/** Seconds after which a press is a hold that ends with it, instead of a tap that turns something on. */
const HOLD = 0.3;

type Point = { x: number; y: number };
/** The style sheet turns the page by 90 degrees then. */
const upright = matchMedia('(orientation: portrait)');
/** Where something on the screen is on the page. */
export const onPage = ({ clientX: x, clientY: y }: { clientX: number; clientY: number }): Point =>
  upright.matches ? { x: y, y: innerWidth - x } : { x, y };
/** Where the middle of an element is on the page. */
export function middleOf(target: HTMLElement) {
  const { left, top, width, height } = target.getBoundingClientRect();
  return onPage({ clientX: left + width / 2, clientY: top + height / 2 });
}
const distance = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y);

/** Two thumbs: a stick that comes to wherever the left one lands, and buttons under the right one. */
export class TouchInput {
  readonly controls: Controls = {
    ...{ pitch: 0, roll: 0, yaw: 0, throttle: 0.6 },
    ...{ afterburner: false, brake: 0, drop: false },
  };
  /** Look offset in radians, applied by the camera. */
  readonly look = { yaw: 0, pitch: 0 };
  onCommand: (command: Command) => void = () => {};
  readonly #stick = element('stick');
  readonly #faster = element('faster');
  readonly #slower = element('slower');
  readonly #special = element('special');
  /** Which finger has the stick, and where the middle of that is. */
  #thumb?: { id: number; middle: Point };
  #tilt: Point = { x: 0, y: 0 };
  /** Which button each finger is on. */
  readonly #held = new Map<number, HTMLElement>();
  /** The finger that looks around, and where it was. */
  #looking?: { id: number; at: Point };
  #dropping = false;
  /** The press that opened the tanks closes them at its end, if that is long after its start. */
  #opened = Number.POSITIVE_INFINITY;

  constructor(view: HTMLElement) {
    this.#listen(this.#stick, {
      down: (id, at) => {
        this.#thumb ??= { id, middle: at };
        if (this.#thumb.id === id) this.#moveStick(at);
      },
      move: (id, at) => this.#thumb?.id === id && this.#moveStick(at),
      up: (id) => this.#thumb?.id === id && this.#letGo(),
    });
    this.#listen(element('pad'), {
      down: (id, at, target) => this.#press(id, target.closest('button') ?? this.#nearest(at)),
      move: (id, at) => {
        // From one end of the lever to the other, a thumb slides without lifting.
        const button = this.#held.get(id);
        if (button === this.#special || button?.id === 'camera') return;
        this.#hold(id, this.#nearest(at));
      },
      up: (id) => {
        if (this.#held.get(id) === this.#special && performance.now() - this.#opened > HOLD * 1000)
          this.#dropping = false;
        this.#hold(id);
      },
    });
    this.#listen(view, {
      down: (id, at) => {
        this.#looking ??= { id, at };
      },
      move: (id, at) => {
        if (this.#looking?.id !== id) return;
        const before = this.#looking.at;
        this.look.yaw -= (at.x - before.x) * 0.006;
        this.look.pitch = clamp(this.look.pitch - (at.y - before.y) * 0.005, -1.2, 1.2);
        this.#looking.at = at;
      },
      up: (id) => {
        if (this.#looking?.id !== id) return;
        this.#looking = undefined;
        // Whole turns are dropped, so the view returns the short way round.
        this.look.yaw = Math.atan2(Math.sin(this.look.yaw), Math.cos(this.look.yaw));
      },
    });
    // A long press means nothing but itself.
    window.addEventListener('contextmenu', (e) => e.preventDefault());
    window.addEventListener('blur', () => this.release());
  }

  /** A finger belongs to what it landed on until it is lifted, wherever it goes. */
  #listen(
    target: HTMLElement,
    on: {
      down: (id: number, at: Point, target: Element) => void;
      move: (id: number, at: Point) => void;
      up: (id: number) => void;
    },
  ) {
    // Or Safari takes a finger from the edge of the screen for a step back.
    target.addEventListener('touchstart', (e) => e.preventDefault());
    target.addEventListener('pointerdown', (e) => {
      target.setPointerCapture(e.pointerId);
      on.down(e.pointerId, onPage(e), e.target as Element);
    });
    target.addEventListener('pointermove', (e) => on.move(e.pointerId, onPage(e)));
    // Comes after a finger was lifted as well as when the system took it away.
    target.addEventListener('lostpointercapture', (e) => on.up(e.pointerId));
  }

  #moveStick(at: Point) {
    if (!this.#thumb) return;
    const { middle } = this.#thumb;
    const far = distance(at, middle);
    if (far > LEASH) {
      middle.x += ((at.x - middle.x) * (far - LEASH)) / far;
      middle.y += ((at.y - middle.y) * (far - LEASH)) / far;
    }
    const share = 1 / Math.max(distance(at, middle), TRAVEL);
    const [x, y] = [(at.x - middle.x) * share, (at.y - middle.y) * share];
    // Along a diagonal, a stick in a round hole gets less far than a player means.
    this.#tilt = { x: clamp(x * 1.18, -1, 1), y: clamp(y * 1.18, -1, 1) };
    const { offsetLeft, offsetTop } = this.#stick;
    const place = `--x:${middle.x - offsetLeft}px;--y:${middle.y - offsetTop}px`;
    this.#stick.setAttribute('style', `${place};--dx:${x * THROW}px;--dy:${y * THROW}px`);
    this.#stick.classList.add('held');
  }

  #letGo() {
    this.#thumb = undefined;
    this.#tilt = { x: 0, y: 0 };
    this.#stick.removeAttribute('style');
    this.#stick.classList.remove('held');
  }

  /** The end of the lever that a finger is on or near. */
  #nearest(at: Point) {
    return [this.#faster, this.#slower].find((button) => distance(at, middleOf(button)) < REACH);
  }

  #press(id: number, button?: HTMLElement) {
    this.#hold(id, button);
    if (button?.id === 'camera') this.onCommand('camera');
    if (button !== this.#special) return;
    navigator.vibrate?.(12);
    this.controls.afterburner = !this.controls.afterburner;
    this.#dropping = !this.#dropping;
    this.#opened = this.#dropping ? performance.now() : Number.POSITIVE_INFINITY;
  }

  /** Puts a finger on a button, or on none. */
  #hold(id: number, button?: HTMLElement) {
    const before = this.#held.get(id);
    if (before === button) return;
    this.#held.delete(id);
    if (button) this.#held.set(id, button);
    for (const b of [before, button]) b?.classList.toggle('held', this.#holds(b));
  }

  #holds(button: HTMLElement) {
    return [...this.#held.values()].includes(button);
  }

  recentre() {
    this.look.yaw = 0;
    this.look.pitch = 0;
  }

  /** Lets go of everything, for example when the menu opens. */
  release() {
    this.#letGo();
    for (const id of this.#held.keys()) this.#hold(id);
    this.#looking = undefined;
    this.#dropping = false;
  }

  /** Turns fingers into controls. Returns true while the player is steering. */
  update(
    dt: number,
    options: {
      flying: boolean;
      hasAfterburner: boolean;
      loaded: boolean;
      craft: Aircraft;
      airframe: Airframe;
    },
  ): boolean {
    const { flying, hasAfterburner, loaded, craft, airframe } = options;
    if (!this.#looking) {
      const left = Math.exp(-dt * 4);
      this.look.yaw *= left;
      this.look.pitch *= left;
    }
    if (!flying) return false;
    const c = this.controls;
    Object.assign(c, steer(this.#tilt, craft, airframe));
    const lever = { faster: this.#holds(this.#faster), slower: this.#holds(this.#slower) };
    moveLever(c, lever, hasAfterburner, dt);
    if (!loaded && !this.#holds(this.#special)) this.#dropping = false;
    c.drop = this.#dropping;
    return !!this.#thumb || lever.faster || lever.slower;
  }
}
