import { clamp, smoothstep } from '../math.ts';
import { GEO_ALTITUDE, weight as weightAt } from '../sim/earth.ts';
import type { World } from '../world.ts';

const WEIGHT_AT_SEA = weightAt(0);

/** Some seconds of noise that fades out towards high tones, as everything soft does. */
function noiseBuffer(context: AudioContext) {
  const seconds = 7;
  const buffer = context.createBuffer(2, context.sampleRate * seconds, context.sampleRate);
  for (let channel = 0; channel < 2; channel++) {
    const data = buffer.getChannelData(channel);
    let [a, b, c] = [0, 0, 0];
    for (let i = 0; i < data.length; i++) {
      const white = Math.random() * 2 - 1;
      a = 0.997 * a + white * 0.0297;
      b = 0.963 * b + white * 0.0741;
      c = 0.57 * c + white * 0.2;
      data[i] = (a + b + c + white * 0.05) * 0.5;
    }
    // Without a click where it starts over.
    const fade = context.sampleRate / 2;
    for (let i = 0; i < fade; i++) {
      const t = i / fade;
      const end = data.length - fade + i;
      data[i] = (data[i] as number) * Math.sqrt(t) + (data[end] as number) * Math.sqrt(1 - t);
    }
  }
  return buffer;
}

type Bed = { gain: GainNode; filter: BiquadFilterNode };

/** Everything that is heard, made while it plays: sea, air, the motors, a clock without a clock. */
export class Sound {
  readonly #context = new AudioContext();
  readonly #master = this.#context.createGain();
  readonly #hall = this.#context.createConvolver();
  readonly #beds;
  readonly #hum;
  #lastPetals = 0;
  #lastSpeed = 0;
  #inside = 0;
  #sinceJoint = 0;
  #on = true;
  #quiet = false;

  constructor() {
    const context = this.#context;
    const limiter = context.createDynamicsCompressor();
    limiter.threshold.value = -14;
    limiter.ratio.value = 6;
    this.#master.gain.value = 0;
    this.#master.connect(limiter).connect(context.destination);
    this.#hall.buffer = this.#echo(2.6);
    const wet = context.createGain();
    wet.gain.value = 0.5;
    this.#hall.connect(wet).connect(this.#master);

    const noise = noiseBuffer(context);
    this.#beds = {
      sea: this.#bed(noise, 'lowpass', 620, 0.4, 0.61),
      foam: this.#bed(noise, 'bandpass', 2300, 0.5, 1.13),
      wind: this.#bed(noise, 'bandpass', 380, 0.8, 0.87),
      room: this.#bed(noise, 'lowpass', 210, 0.3, 0.5),
      shimmer: this.#bed(noise, 'bandpass', 5200, 3, 1.7),
    };
    this.#swell(this.#beds.sea.gain, 0.11, 0.5);
    this.#swell(this.#beds.foam.gain, 0.083, 0.85);
    this.#swell(this.#beds.wind.gain, 0.17, 0.35);

    const filter = context.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.value = 190;
    const gain = context.createGain();
    gain.gain.value = 0;
    // Just off a fifth, so that it breathes.
    const tones = [48, 48.13, 72.2, 96.4].map((frequency, i) => {
      const tone = context.createOscillator();
      tone.type = i < 2 ? 'triangle' : 'sine';
      tone.frequency.value = frequency;
      const share = context.createGain();
      share.gain.value = [0.5, 0.4, 0.22, 0.12][i] as number;
      tone.connect(share).connect(filter);
      tone.start();
      return { tone, frequency };
    });
    filter.connect(gain).connect(this.#master);
    this.#hum = { gain, filter, tones };
  }

  /** Browsers allow sound only once someone has clicked. */
  async start() {
    await this.#context.resume();
    this.#fade(this.#on ? 0.9 : 0, 1.5);
  }

  toggle() {
    this.#on = !this.#on;
    this.#fade(this.#on && !this.#quiet ? 0.9 : 0, 0.3);
    return this.#on;
  }

  /** Silent while the page is hidden or the film is paused. */
  hush(quiet: boolean) {
    this.#quiet = quiet;
    this.#fade(this.#on && !quiet ? 0.9 : 0, 0.5);
  }

  #fade(to: number, seconds: number) {
    this.#master.gain.setTargetAtTime(to, this.#context.currentTime, seconds);
  }

  #echo(seconds: number) {
    const { sampleRate } = this.#context;
    const buffer = this.#context.createBuffer(2, sampleRate * seconds, sampleRate);
    for (let channel = 0; channel < 2; channel++) {
      const data = buffer.getChannelData(channel);
      let low = 0;
      for (let i = 0; i < data.length; i++) {
        const t = i / data.length;
        low += (Math.random() * 2 - 1 - low) * (0.5 - 0.4 * t);
        data[i] = low * (1 - t) ** 3.2;
      }
    }
    return buffer;
  }

  #bed(
    noise: AudioBuffer,
    type: BiquadFilterType,
    frequency: number,
    q: number,
    rate: number,
  ): Bed {
    const context = this.#context;
    const source = context.createBufferSource();
    source.buffer = noise;
    source.loop = true;
    source.playbackRate.value = rate;
    const filter = context.createBiquadFilter();
    filter.type = type;
    filter.frequency.value = frequency;
    filter.Q.value = q;
    const gain = context.createGain();
    gain.gain.value = 0;
    source.connect(filter).connect(gain).connect(this.#master);
    source.start(0, Math.random() * 5);
    return { gain, filter };
  }

  /** Makes a bed come and go in waves, by a share of its loudness. */
  #swell(bed: GainNode, frequency: number, depth: number) {
    const context = this.#context;
    const waves = context.createGain();
    bed.disconnect();
    bed.connect(waves).connect(this.#master);
    waves.gain.value = 1 - depth / 2;
    for (const [share, ratio] of [
      [0.32, 1],
      [0.18, 1.71],
    ] as const) {
      const slow = context.createOscillator();
      slow.frequency.value = frequency * ratio;
      const by = context.createGain();
      by.gain.value = depth * share;
      slow.connect(by).connect(waves.gain);
      slow.start();
    }
  }

  /** A struck tone with its overtones, that dies away. */
  #strike(
    frequency: number,
    loudness: number,
    seconds: number,
    partials: readonly number[],
    delay = 0,
  ) {
    const context = this.#context;
    const from = context.currentTime + delay;
    for (const [i, ratio] of partials.entries()) {
      const tone = context.createOscillator();
      tone.frequency.value = frequency * ratio;
      const gain = context.createGain();
      const own = seconds / (1 + i * 0.7);
      gain.gain.setValueAtTime(0, from);
      gain.gain.linearRampToValueAtTime(loudness / (1 + i * 1.6), from + 0.004);
      gain.gain.exponentialRampToValueAtTime(1e-5, from + own);
      tone.connect(gain);
      gain.connect(this.#master);
      gain.connect(this.#hall);
      tone.start(from);
      tone.stop(from + own + 0.1);
    }
  }

  /** Two soft notes as the climber sets off. */
  chime() {
    this.#strike(587.3, 0.05, 4.5, [1, 2.01, 3.03]);
    this.#strike(440, 0.05, 6, [1, 2.01, 3.03], 0.9);
  }

  /** The pendulum at its lowest point: brass, very quiet. */
  swing() {
    if (this.#inside < 0.5) return;
    this.#strike(1370, 0.0042 * this.#inside, 0.16, [1, 2.76]);
  }

  /** The wheels cross a joint of the ribbon. */
  #joint(loudness: number) {
    for (const delay of [0, 0.17]) this.#strike(61, loudness, 0.32, [1, 1.52, 2.3], delay);
  }

  update(world: World, playing: boolean) {
    const { view, climber, climbSpeed, petals, weight, dt } = world;
    const height = Math.max(view.eye[1], 0);
    const inside = world.inside ? 1 : 0;
    const now = this.#context.currentTime;
    const set = (gain: GainNode, value: number, pace = 0.5) =>
      gain.gain.setTargetAtTime(value, now, pace);
    this.#inside += (inside - this.#inside) * Math.min(dt * 3, 1);

    // Sound needs air. Without it, only what comes through the ribbon and the hull is left.
    const air = Math.exp(-height / 9000);
    const near = 1 / (1 + Math.hypot(view.eye[0], view.eye[2], view.eye[1] - climber) / 90);
    const moving = clamp(climbSpeed / 30);
    const muffled = inside ? 0.18 : 1;
    const { sea, foam, wind, room, shimmer } = this.#beds;
    set(sea.gain, 0.6 * Math.exp(-height / 260) * muffled);
    set(foam.gain, 0.12 * Math.exp(-height / 60) * muffled);
    const breeze =
      0.05 + (inside || near > 0.4 ? 0.5 : 0.12) * moving * smoothstep(20, 400, height);
    set(wind.gain, breeze * air * (inside ? 0.35 : 1));
    wind.filter.frequency.setTargetAtTime(inside ? 260 : 420 + 260 * moving, now, 1);
    // The motors lift what the climber weighs, and so have ever less to do on the way.
    const effort = 0.12 + 0.88 * Math.sqrt(clamp(weight / WEIGHT_AT_SEA));
    // At rest there is only the breath of the ventilation, and in the dome of the station hardly that.
    const dome = Math.abs(height - GEO_ALTITUDE) < 200 ? 0.035 : 0;
    set(room.gain, Math.max(inside * (0.07 + 0.16 * moving * effort), dome), 1.2);
    const through = inside ? 1 : near * (0.12 + 0.5 * air);
    set(this.#hum.gain, 0.11 * moving * effort * through, 0.9);
    this.#hum.filter.frequency.setTargetAtTime(inside ? 210 : 120, now, 0.5);
    for (const { tone, frequency } of this.#hum.tones) {
      tone.frequency.setTargetAtTime(
        frequency * (0.7 + 0.3 * Math.sqrt(climbSpeed / 30)),
        now,
        1.5,
      );
    }

    const setsOff = climbSpeed > 0.5 && this.#lastSpeed <= 0.5 && !world.cut;
    this.#lastSpeed = climbSpeed;
    if (setsOff && playing && (inside || air > 0.5)) this.chime();

    // The petals tremble as they open and fold.
    const change = Math.abs(petals - this.#lastPetals) / Math.max(dt, 1e-3);
    this.#lastPetals = petals;
    set(shimmer.gain, world.cut ? 0 : clamp(change * 3) * 0.05 * Math.max(inside, near), 0.3);

    if (playing && climbSpeed > 1) {
      this.#sinceJoint += Math.min(dt, 0.1) * (0.35 + 0.65 * Math.min(climbSpeed / 60, 1));
      if (this.#sinceJoint > 2.1) {
        this.#sinceJoint = 0;
        this.#joint(0.05 * effort * (inside ? 1 : 0.25 * near));
      }
    }
  }
}
