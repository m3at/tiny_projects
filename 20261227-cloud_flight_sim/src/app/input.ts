import { clamp } from '../math.ts';
import type { Controls } from '../sim/control.ts';
import { GamepadReader, Pad } from './gamepad.ts';
import type { Weather } from './settings.ts';
import { Throttle } from './throttle.ts';

export type Command =
  | ('camera' | 'aircraft' | 'assist' | 'pause' | 'lost' | 'hide' | 'panel' | 'recentre' | 'close')
  | Weather;

const KEY_COMMANDS = new Map<string, Command>([
  ['KeyC', 'camera'],
  ['KeyF', 'aircraft'],
  ['KeyX', 'assist'],
  ['KeyP', 'pause'],
  ['KeyH', 'hide'],
  ['KeyM', 'panel'],
  ['Escape', 'close'],
  ['Digit1', 'clear'],
  ['Digit2', 'fair'],
  ['Digit3', 'towering'],
  ['Digit4', 'broken'],
  ['Digit5', 'tempest'],
]);

const PAD_COMMANDS: Record<number, Command> = {
  [Pad.A]: 'assist',
  [Pad.X]: 'aircraft',
  [Pad.Y]: 'camera',
  [Pad.View]: 'pause',
  [Pad.Menu]: 'panel',
  [Pad.RightStick]: 'recentre',
};

const FLYING_KEYS = /^(Key[WASDQE]|Arrow\w+|Shift\w+|Space)$/;
const HELD_KEYS = /^(Key[BG]|Comma|Period)$/;
/** A held D-pad repeats after a pause while it operates the menu, in seconds. */
const REPEAT = { delay: 0.35, interval: 0.09 };

/** Milliseconds after which a pointer that rests on the image disappears. */
const POINTER_REST = 1500;

/** Finer near the centre, still reaching full deflection. */
const curve = (v: number) => v * (0.4 + 0.6 * Math.abs(v));

/** Merges keyboard and gamepad into control inputs. Whichever was used last is in charge. */
export class Input {
  readonly controls: Controls = {
    pitch: 0,
    roll: 0,
    yaw: 0,
    throttle: 0.6,
    afterburner: false,
    brake: 0,
    drop: false,
  };
  /** Look offset in radians, applied by the camera. */
  readonly look = { yaw: 0, pitch: 0 };
  /** Change of the camera's distance, from -1 (closer) to 1. */
  zoom = 0;
  /** Change of the time of day, from -1 (earlier) to 1. */
  clock = 0;
  /** Whether the throttle or the airbrake moves, or was just asked to. */
  power = false;
  source: 'keyboard' | 'gamepad' = 'keyboard';
  readonly pad = new GamepadReader();
  onCommand: (command: Command) => void = () => {};
  /** Asks to look from so many times as far. */
  onZoom: (factor: number) => void = () => {};
  /** Receives gamepad buttons before they become commands; returns true to consume them. */
  onButton: (button: number) => boolean = () => false;
  /** The gamepad in use went away, or one was connected that cannot be read. */
  onConnection: (state: 'lost' | 'unknown') => void = () => {};
  readonly #throttle = new Throttle();
  /** "Faster" or "slower" was held a moment ago. */
  #pressing = false;
  readonly #held = new Set<string>();
  #dragging = false;
  /** The gamepad opened the tanks, which stay open until they are empty or it closes them. */
  #dropping = false;
  /** The unreadable gamepad has been mentioned. */
  #reported = false;
  #repeatIn = REPEAT.delay;
  /** Buttons whose current press went to the menu, so it means nothing else. */
  readonly #taken = new Set<number>();
  /** Ignores the gamepad's sticks and triggers until they are let go once. */
  #blocked = true;

  constructor(surface: HTMLElement) {
    window.addEventListener('keydown', (e) => {
      // macOS sends no keyup for keys pressed with Cmd held, so they would stick.
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      // A focused control keeps the keys that operate it; the rest still fly.
      const control = (e.target as HTMLElement).closest('input, button, summary');
      if (control && /^(Arrow\w+|Space|Enter|Tab)$/.test(e.code)) return;
      const command = KEY_COMMANDS.get(e.code);
      if (FLYING_KEYS.test(e.code) || HELD_KEYS.test(e.code)) {
        e.preventDefault();
        this.#held.add(e.code);
      } else if (command && !e.repeat) {
        this.onCommand(command);
      }
    });
    window.addEventListener('keyup', (e) => {
      if (e.key === 'Meta') this.#held.clear();
      else this.#held.delete(e.code);
    });
    window.addEventListener('blur', () => this.release());
    document.addEventListener('visibilitychange', () => this.release());

    surface.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      surface.setPointerCapture(e.pointerId);
      this.#dragging = true;
    });
    let rest = 0;
    surface.addEventListener('pointermove', (e) => {
      surface.classList.add('pointed-at');
      clearTimeout(rest);
      rest = window.setTimeout(() => surface.classList.remove('pointed-at'), POINTER_REST);
      if (!this.#dragging) return;
      this.look.yaw -= e.movementX * 0.005;
      this.look.pitch = clamp(this.look.pitch - e.movementY * 0.004, -1.2, 1.2);
    });
    const release = () => {
      this.#dragging = false;
      // Whole turns are dropped, so the view returns the short way round.
      this.look.yaw = Math.atan2(Math.sin(this.look.yaw), Math.cos(this.look.yaw));
    };
    surface.addEventListener(
      'wheel',
      (e) => {
        // Not the page, which a pinch would zoom.
        e.preventDefault();
        this.onZoom(Math.exp(clamp(e.deltaY, -60, 60) * 0.004));
      },
      { passive: false },
    );
    surface.addEventListener('pointerup', release);
    surface.addEventListener('pointercancel', release);
  }

  recentre() {
    this.look.yaw = 0;
    this.look.pitch = 0;
  }

  /** Lets go of everything, for example when the window loses focus. */
  release() {
    this.#held.clear();
    this.#dragging = false;
    this.#blocked = true;
  }

  /**
   * `flying` is false while paused, when looking around should last, and `menu` is true while it
   * has the D-pad. `loaded` is true with water on board. Returns true while the player is steering.
   */
  update(
    dt: number,
    options: { flying: boolean; menu: boolean; hasAfterburner: boolean; loaded: boolean },
  ): boolean {
    if (this.pad.poll()) {
      this.#blocked = true;
      if (this.source === 'gamepad') {
        this.source = 'keyboard';
        this.onConnection('lost');
      }
    }
    if (this.pad.unknown && !this.#reported) this.onConnection('unknown');
    this.#reported = this.pad.unknown;
    this.#pressButtons(dt);

    const { x, y, lookX, lookY, lt, rt } = this.pad.sticks;
    const padSteers = !!(x || y || lt || rt || this.pad.held(Pad.LB) || this.pad.held(Pad.RB));
    if (!padSteers) this.#blocked = false;
    const held = (...codes: string[]) => Number(codes.some((code) => this.#held.has(code)));
    const keysSteer = [...this.#held].some((code) => FLYING_KEYS.test(code));
    if (keysSteer) this.source = 'keyboard';
    else if (padSteers && !this.#blocked) this.source = 'gamepad';

    const c = this.controls;
    let [faster, slower] = [false, false];
    this.clock = held('Period') - held('Comma');
    if (this.source === 'gamepad') {
      const live = this.#blocked ? 0 : 1;
      c.roll = curve(x) * live;
      c.pitch = curve(y) * live;
      c.yaw = curve(rt - lt) * live;
      if (live) [faster, slower] = [this.pad.held(Pad.RB), this.pad.held(Pad.LB)];
    } else {
      // Keys are all or nothing; easing them in makes small corrections possible.
      const ease = (current: number, target: number) => {
        const next = current + (target - current) * Math.min(dt * (target === 0 ? 16 : 9), 1);
        return Math.abs(next) < 0.01 && target === 0 ? 0 : next;
      };
      // Keys stop just short of full deflection, which lifts the fighter's limits without assist.
      const pitch = held('KeyS', 'ArrowDown') - held('KeyW', 'ArrowUp');
      c.pitch = ease(c.pitch, pitch * 0.95);
      c.roll = ease(c.roll, held('KeyD', 'ArrowRight') - held('KeyA', 'ArrowLeft'));
      c.yaw = ease(c.yaw, held('KeyE') - held('KeyQ'));
      faster = held('ShiftLeft', 'ShiftRight') > 0;
      slower = held('Space') > 0;
    }
    const { throttle } = c;
    const twice = this.#throttle.update(c, { faster, slower }, options, dt);
    const pressing = faster || slower;
    this.power = pressing && (!this.#pressing || c.throttle !== throttle || c.brake > 0);
    this.#pressing = pressing;
    // The key takes over, so that letting go of it closes them.
    if (!options.loaded || held('KeyG')) this.#dropping = false;
    if (twice && this.source === 'gamepad') this.#dropping = !this.#dropping;
    c.drop = held('KeyG') > 0 || this.#dropping;

    this.#updateLook(dt, lookX, lookY, options);
    return keysSteer || (padSteers && !this.#blocked);
  }

  #pressButtons(dt: number) {
    for (const button of this.pad.pressed()) {
      this.source = 'gamepad';
      this.#repeatIn = REPEAT.delay;
      const command = PAD_COMMANDS[button];
      if (this.onButton(button)) this.#taken.add(button);
      else if (command) this.onCommand(command);
    }
    for (const button of this.#taken) if (!this.pad.held(button)) this.#taken.delete(button);
    const direction = [Pad.Up, Pad.Down, Pad.Left, Pad.Right].find((b) => this.pad.held(b));
    if (direction === undefined) return;
    this.#repeatIn -= dt;
    if (this.#repeatIn > 0) return;
    this.#repeatIn = REPEAT.interval;
    this.onButton(direction);
  }

  #updateLook(
    dt: number,
    lookX: number,
    lookY: number,
    { flying, menu }: { flying: boolean; menu: boolean },
  ) {
    const { pad } = this;
    // The menu has the D-pad while it is open.
    this.zoom = menu ? 0 : Number(pad.held(Pad.Down)) - Number(pad.held(Pad.Up));
    if (this.#dragging) return;
    // Glances and the stick set an angle that springs back when released.
    const back = (pad.held(Pad.B) && !this.#taken.has(Pad.B)) || this.#held.has('KeyB');
    const side = menu ? 0 : Number(pad.held(Pad.Left)) - Number(pad.held(Pad.Right));
    const yaw = back ? Math.PI : (side * Math.PI) / 2 - lookX * 2;
    const steered = back || side !== 0 || lookX !== 0 || lookY !== 0;
    if (!steered && !flying) return;
    const blend = 1 - Math.exp(-dt * (steered || this.source === 'gamepad' ? 10 : 2.5));
    this.look.yaw += (yaw - this.look.yaw) * blend;
    this.look.pitch += (-lookY * 0.85 - this.look.pitch) * blend;
  }
}
