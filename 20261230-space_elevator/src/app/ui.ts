import { indexAt, startOf } from '../film/film.ts';
import { PLACES } from '../film/free.ts';
import type { Journey } from '../film/journey.ts';
import { LENGTH, SHOTS } from '../film/shots.ts';
import { clamp } from '../math.ts';
import { altitudeAt } from '../sim/climb.ts';
import { GEO_ALTITUDE } from '../sim/earth.ts';
import type { World } from '../world.ts';
import type { Sound } from './audio.ts';

const find = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

/** Places on the ribbon that have a name. */
const MARKS: readonly [altitude: number, name: string][] = [
  [0, 'The sea'],
  [12e3, 'Above the clouds'],
  [100e3, 'Edge of space'],
  [1700e3, 'First night'],
  [3900e3, 'Weight of Mars'],
  [8900e3, 'Weight of the moon'],
  [GEO_ALTITUDE, 'Geostationary'],
];

/** The line shows what is near the ground as large as what is far above. */
const BEND = 5000;
const FULL = Math.log(1 + GEO_ALTITUDE / BEND);
const toLine = (altitude: number) => Math.log(1 + Math.max(altitude, 0) / BEND) / FULL;
const fromLine = (share: number) => (Math.exp(share * FULL) - 1) * BEND;

const KEYS: readonly [keys: string, does: string][] = [
  ['Drag', 'Look around'],
  ['Wheel', 'Closer, wider'],
  ['Space', 'Pause'],
  ['← →', 'Scene before, scene after'],
  ['Enter', 'Leave the film, return to it'],
  ['W A S D, Q E', 'Fly, down and up'],
  ['Shift, Alt', 'Faster, slower'],
  ['1 2 3 4', 'Cabin, beside, above, below'],
  ['M', 'Sound'],
  ['H', 'Hide everything but the picture'],
];

const kilometres = (altitude: number) => {
  if (altitude < 9950) {
    return altitude < 1000
      ? `${Math.max(Math.round(altitude), 0)} m`
      : `${(altitude / 1000).toFixed(1)} km`;
  }
  return `${Math.round(altitude / 1000).toLocaleString('en-US')} km`;
};

const clock = (days: number) => {
  const minutes = Math.floor((days - Math.floor(days)) * 1440);
  return `${`${Math.floor(minutes / 60)}`.padStart(2, '0')}:${`${minutes % 60}`.padStart(2, '0')}`;
};

/** Words and controls over the picture. */
export class Ui {
  readonly #journey: Journey;
  readonly #sound: Sound;
  readonly #words = find('words');
  readonly #title = find('title');
  readonly #altitude = find('altitude');
  readonly #moment = find('moment');
  readonly #height = find<HTMLInputElement>('height');
  readonly #hour = find<HTMLInputElement>('hour');
  #idleSince = performance.now();
  #scene = -1;
  #freshUntil = 0;

  constructor(journey: Journey, sound: Sound) {
    this.#journey = journey;
    this.#sound = sound;
    find('marks').append(
      ...MARKS.map(([altitude, name]) => {
        const item = document.createElement('li');
        item.textContent = name;
        item.style.bottom = `${toLine(altitude) * 100}%`;
        return item;
      }),
    );
    find('keys').append(
      ...KEYS.flatMap((row) =>
        row.map((text, i) => {
          const item = document.createElement(i ? 'dd' : 'dt');
          item.textContent = text;
          return item;
        }),
      ),
    );
    find('places').append(
      ...PLACES.map(({ name }, i) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = name;
        button.addEventListener('click', () => {
          journey.visit(i);
          find('view').focus();
        });
        return button;
      }),
    );
    this.#height.addEventListener('input', () => this.#goTo(fromLine(Number(this.#height.value))));
    this.#hour.addEventListener('input', () => {
      journey.free.hour = Number(this.#hour.value);
    });
    find('play').addEventListener('click', () => this.pause());
    find('mode').addEventListener('click', () => this.switchMode());
    find('sound').addEventListener('click', () => this.mute());
    find('help').addEventListener('click', () => this.help());
    // Keys belong to the picture again once a click has done its work. Whoever uses Tab keeps their place.
    addEventListener('click', ({ detail, target }) => {
      if (detail > 0 && target instanceof HTMLButtonElement) find('view').focus();
    });
    addEventListener('pointerup', ({ target }) => {
      if (target instanceof HTMLInputElement) find('view').focus();
    });
    for (const type of ['pointermove', 'pointerdown', 'keydown', 'wheel']) {
      addEventListener(type, () => this.wake(), { passive: true });
    }
  }

  wake() {
    this.#idleSince = performance.now();
  }

  #goTo(altitude: number) {
    const journey = this.#journey;
    if (journey.mode === 'free') {
      journey.free.goTo(altitude);
      journey.cut();
      return;
    }
    // The moment of the film at which the climber is nearest to that height.
    let best = { time: 0, off: Number.POSITIVE_INFINITY };
    for (let time = 0; time < LENGTH; time += 0.5) {
      const shot = SHOTS[indexAt(time)] as (typeof SHOTS)[number];
      const t = (time - startOf(indexAt(time))) / shot.seconds;
      const days =
        typeof shot.days === 'function'
          ? shot.days(t)
          : shot.days[0] + (shot.days[1] - shot.days[0]) * t;
      const off = Math.abs(toLine(altitudeAt(days)) - toLine(altitude));
      if (off < best.off - 1e-6) best = { time, off };
    }
    journey.jump(best.time);
  }

  pause() {
    const { ended } = this.#journey;
    if (ended) this.#journey.jump(0);
    this.#journey.playing = ended || !this.#journey.playing;
    this.#sound.hush(!this.#journey.playing);
  }

  switchMode() {
    if (this.#journey.mode === 'film') {
      this.#journey.escape();
    } else {
      this.#journey.rejoin();
      this.#journey.playing = true;
    }
    this.#sound.hush(false);
    // Keys should go to the picture from here on.
    find('view').focus();
  }

  mute() {
    const on = this.#sound.toggle();
    find('sound').textContent = on ? 'Sound on' : 'Sound off';
    find('sound').setAttribute('aria-pressed', `${on}`);
  }

  help() {
    const keys = find('keys');
    keys.hidden = !keys.hidden;
    find('help').setAttribute('aria-expanded', `${!keys.hidden}`);
  }

  step(by: -1 | 1) {
    const { time } = this.#journey;
    const index = indexAt(time);
    // Shortly after a scene began, back means the one before.
    const back = by < 0 && time - startOf(index) > 3 ? 0 : by;
    if (index + back >= SHOTS.length) return;
    this.#journey.jump(startOf(index + back));
  }

  update(world: World) {
    const { mode, playing, ended } = this.#journey;
    const { classList } = document.body;
    const now = performance.now();
    const free = mode === 'free';
    classList.toggle('free', free);
    classList.toggle('reading', !find('keys').hidden);
    classList.toggle(
      'idle',
      now - this.#idleSince > 2800 && ((playing && !ended) || free) && !!find('keys').hidden,
    );

    const picture = this.#journey.picture();
    if (picture.index !== this.#scene) {
      this.#scene = picture.index;
      this.#freshUntil = now + 7000;
    }
    classList.toggle('fresh', now < this.#freshUntil);
    find('place').classList.toggle('fresh', now < this.#freshUntil && !free);

    const line = (picture.shot.words ?? []).find(
      ({ at, lasts = 6.5 }) => picture.since >= at && picture.since < at + lasts,
    );
    for (const [element, on] of [
      [this.#words, !!line && !line.title],
      [this.#title, !!line?.title],
    ] as const) {
      if (on && line) element.textContent = line.text;
      element.classList.toggle('on', on && !free);
    }

    const height = free ? world.view.eye[1] : world.climber;
    const text = kilometres(height);
    if (this.#altitude.textContent !== text) this.#altitude.textContent = text;
    const day = Math.floor(world.days) + 1;
    const share = clamp(world.weight / 9.78, 0, 1);
    const felt = share < 0.005 ? 'Weightless' : `${Math.round(share * 100)}% of your weight`;
    const place = free ? 'Your eyes' : 'The climber';
    const moment = `${place}. Day ${day}, ${clock(world.days)}. ${felt}`;
    if (this.#moment.textContent !== moment) this.#moment.textContent = moment;

    if (document.activeElement !== this.#height || !free) {
      this.#height.value = `${toLine(world.climber)}`;
      this.#height.setAttribute('aria-valuetext', text);
    }
    if (free) this.#hour.value = `${this.#journey.free.hour}`;
    this.#label('play', ended ? 'Watch again' : playing ? 'Pause' : 'Play');
    this.#label('mode', free ? 'Return to the film' : 'Leave the film');
    find('play').style.display = free ? 'none' : '';
  }

  #label(id: string, text: string) {
    const button = find(id);
    if (button.textContent !== text) button.textContent = text;
  }
}
