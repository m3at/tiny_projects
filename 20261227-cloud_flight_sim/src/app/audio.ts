import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import type { AircraftModel } from '../sim/airframe.ts';

type EngineState = {
  model: AircraftModel;
  /** Engine power and afterburner in [0, 1]. */
  power: number;
  afterburner: number;
  speed: number;
};

/** What the world sounds like where the aircraft is, each in [0, 1]. */
export type Ambience = {
  surf: number;
  rain: number;
  gale: number;
  /** Of a volcano. */
  rumble: number;
};

/** Noise that never stops: how it is filtered, how loud it gets, and the pace and depth of its swells. */
const BEDS: Record<
  keyof Ambience,
  { filter: BiquadFilterOptions; gain: number; pace: number; depth: number }
> = {
  surf: { filter: { type: 'lowpass', frequency: 750 }, gain: 0.3, pace: 0.13, depth: 0.55 },
  rain: { filter: { type: 'highpass', frequency: 1500 }, gain: 0.09, pace: 0.4, depth: 0.2 },
  gale: { filter: { type: 'bandpass', frequency: 270, Q: 2.5 }, gain: 0.9, pace: 0.21, depth: 0.5 },
  rumble: { filter: { type: 'lowpass', frequency: 75, Q: 2 }, gain: 1.6, pace: 0.7, depth: 0.4 },
};
/** What calls now and then: how far that carries in metres, and the shortest and longest pause in seconds. */
const VOICES = {
  gulls: { reach: 450, pause: [1.2, 4.5] },
  ship: { reach: 4000, pause: [40, 90] },
} as const;
type Voice = keyof typeof VOICES;
/** Positions of the nearest of them, relative to the listener in metres. */
type Voices = Partial<Record<Voice, Vec3>>;

const BED_NAMES = Object.keys(BEDS) as (keyof Ambience)[];

/** Of thunder up close. */
const LOUDNESS = 1.1;

/** Synthesised engine, wind, weather and thunder. */
export class FlightSound {
  enabled = false;
  #graph?: ReturnType<typeof createGraph>;
  /** Seconds until each may call again. */
  readonly #silence: Record<Voice, number> = { gulls: 0, ship: 0 };

  /** Falls silent until the next update. */
  suspend() {
    void this.#graph?.context.suspend();
  }

  update({ model, power, afterburner, speed }: EngineState, ambience: Ambience) {
    // Browsers stay silent until the first click or letter key.
    if (this.enabled && navigator.userActivation.hasBeenActive) this.#graph ??= createGraph();
    if (!this.#graph) return;
    const {
      context,
      oscillators,
      engine,
      tone,
      wind,
      windTone,
      roar,
      roarTone,
      whine,
      turbine,
      beds,
    } = this.#graph;
    if (context.state === (this.enabled ? 'suspended' : 'running')) {
      void (this.enabled ? context.resume() : context.suspend());
    }
    const now = context.currentTime;
    const set = (parameter: AudioParam, value: number, lag = 0.15) =>
      parameter.setTargetAtTime(value, now, lag);
    const jet = model === 'jet';

    const pitch = 38 + power * 34 + speed * 0.05;
    for (const { oscillator, harmonic } of oscillators) {
      set(oscillator.frequency, pitch * harmonic, 0.12);
    }
    set(engine.gain, jet ? 0 : 0.03 + power * 0.07);
    set(tone.frequency, 220 + power * 620);

    set(turbine.frequency, 900 + power * 1500, 0.5);
    set(whine.gain, jet ? 0.004 + power * 0.006 : 0);
    set(roar.gain, jet ? 0.05 + power * 0.16 + afterburner * 0.32 : 0, 0.25);
    set(roarTone.frequency, 130 + power * 260 + afterburner * 240, 0.3);

    set(wind.gain, Math.min((speed / 200) ** 2, 1.4) * (jet ? 0.1 : 0.16), 0.2);
    set(windTone.frequency, 250 + Math.min(speed, 500) * 4, 0.2);

    for (const name of BED_NAMES) set(beds[name].gain, ambience[name] * BEDS[name].gain, 0.6);
  }

  /** Lets gulls cry and ships sound their horns. `right` is the direction of the listener's right ear. */
  voices(heard: Voices, right: Vec3, dt: number) {
    if (this.#graph?.context.state !== 'running') return;
    for (const name of Object.keys(VOICES) as Voice[]) {
      this.#silence[name] -= dt;
      const at = heard[name];
      const { reach, pause } = VOICES[name];
      const distance = at ? vec3.length(at) : Number.POSITIVE_INFINITY;
      if (!at || distance > reach || this.#silence[name] > 0) continue;
      this.#silence[name] = pause[0] + (pause[1] - pause[0]) * Math.random();
      const side = vec3.dot(at, right) / Math.max(distance, 1);
      const near = (1 - distance / reach) ** 2;
      if (name === 'gulls') this.#cry(near, side);
      else this.#horn(near, side);
    }
  }

  #cry(near: number, side: number) {
    if (!this.#graph) return;
    const { context, output } = this.#graph;
    const pitch = 0.85 + 0.35 * Math.random();
    const cries = 1 + Math.floor(Math.random() * 4);
    const ear = new StereoPannerNode(context, { pan: 0.8 * side });
    ear.connect(output);
    for (let i = 0; i < cries; i++) {
      const start = context.currentTime + i * 0.38;
      const level = new GainNode(context, { gain: 0 });
      const throat = new BiquadFilterNode(context, { type: 'bandpass', frequency: 1900, Q: 1.5 });
      const oscillator = new OscillatorNode(context, { type: 'sawtooth' });
      // Up fast, then a long fall: kee-ow.
      oscillator.frequency.setValueAtTime(850 * pitch, start);
      oscillator.frequency.exponentialRampToValueAtTime(1500 * pitch, start + 0.07);
      oscillator.frequency.exponentialRampToValueAtTime(780 * pitch, start + 0.32);
      level.gain.setValueAtTime(0, start);
      level.gain.linearRampToValueAtTime(0.7 * near * 0.85 ** i, start + 0.04);
      level.gain.linearRampToValueAtTime(0, start + 0.33);
      oscillator.connect(throat).connect(level).connect(ear);
      oscillator.start(start);
      oscillator.stop(start + 0.35);
    }
  }

  #horn(near: number, side: number) {
    if (!this.#graph) return;
    const { context, output } = this.#graph;
    const now = context.currentTime;
    const ear = new StereoPannerNode(context, { pan: 0.8 * side });
    const level = new GainNode(context, { gain: 0 });
    // Distance takes the brightness first.
    const air = new BiquadFilterNode(context, { type: 'lowpass', frequency: 250 + 700 * near });
    level.gain.setTargetAtTime(0.4 * near, now, 0.12);
    level.gain.setTargetAtTime(0, now + 2.6, 0.35);
    air.connect(level).connect(ear).connect(output);
    for (const frequency of [98, 98.7, 123]) {
      const oscillator = new OscillatorNode(context, { type: 'sawtooth', frequency });
      oscillator.connect(new GainNode(context, { gain: 0.33 })).connect(air);
      oscillator.start(now);
      oscillator.stop(now + 5);
    }
  }

  /** One part of a roll of thunder: a crack up close, a long low rumble from afar. */
  thunder(distance: number) {
    if (this.#graph?.context.state !== 'running') return;
    const { context, noise, output } = this.#graph;
    const now = context.currentTime;
    const muffled = 1 + distance / 900;
    const cutoff = 220 + 6000 / muffled ** 1.5;
    const fade = Math.min(0.25 + distance / 6000, 1.6);
    const source = new AudioBufferSourceNode(context, { buffer: noise, loop: true });
    const tone = new BiquadFilterNode(context, { type: 'lowpass', frequency: cutoff });
    tone.frequency.setTargetAtTime(cutoff * 0.4, now, fade);
    const level = new GainNode(context, { gain: 0 });
    // The less of the noise gets through the filter, the more of it there has to be.
    const loudness = (LOUDNESS / muffled ** 1.1) * Math.sqrt(4000 / cutoff);
    level.gain.setTargetAtTime(loudness * (0.6 + 0.8 * Math.random()), now, 0.004 * muffled);
    level.gain.setTargetAtTime(0, now + 0.02 * muffled, fade);
    source.connect(tone).connect(level).connect(output);
    source.start(now, Math.random() * noise.duration);
    source.stop(now + fade * 6);
  }
}

function createGraph() {
  const context = new AudioContext();
  const output = new DynamicsCompressorNode(context, { threshold: -14, ratio: 6 });
  output.connect(context.destination);
  const silent = () => new GainNode(context, { gain: 0 });

  const tone = new BiquadFilterNode(context, { type: 'lowpass', frequency: 400 });
  const engine = silent();
  tone.connect(engine).connect(output);
  const voices = [
    { type: 'sawtooth', harmonic: 1, gain: 0.6 },
    { type: 'triangle', harmonic: 1.5, gain: 0.5 },
    { type: 'sawtooth', harmonic: 3.01, gain: 0.12 },
  ] as const;
  const oscillators = voices.map(({ type, harmonic, gain }) => {
    const oscillator = new OscillatorNode(context, { type });
    oscillator.connect(new GainNode(context, { gain })).connect(tone);
    oscillator.start();
    return { oscillator, harmonic };
  });

  const turbine = new OscillatorNode(context, { type: 'triangle', frequency: 900 });
  const whine = silent();
  turbine.connect(whine).connect(output);
  turbine.start();

  const noise = new AudioBuffer({ length: context.sampleRate * 2, sampleRate: context.sampleRate });
  const samples = noise.getChannelData(0);
  for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1;
  const source = new AudioBufferSourceNode(context, { buffer: noise, loop: true });
  const windTone = new BiquadFilterNode(context, { type: 'bandpass', frequency: 500, Q: 0.5 });
  const wind = silent();
  source.connect(windTone).connect(wind).connect(output);
  const roarTone = new BiquadFilterNode(context, { type: 'lowpass', frequency: 200, Q: 1.2 });
  const roar = silent();
  source.connect(roarTone).connect(roar).connect(output);
  const bed = ({ filter, pace, depth }: (typeof BEDS)[keyof Ambience]) => {
    const level = silent();
    const swell = new GainNode(context, { gain: 1 - depth });
    const waves = new OscillatorNode(context, { frequency: pace });
    waves.connect(new GainNode(context, { gain: depth })).connect(swell.gain);
    waves.start();
    source
      .connect(new BiquadFilterNode(context, filter))
      .connect(swell)
      .connect(level)
      .connect(output);
    return level;
  };
  const beds = Object.fromEntries(BED_NAMES.map((name) => [name, bed(BEDS[name])])) as Record<
    keyof Ambience,
    GainNode
  >;
  source.start();
  return {
    beds,
    context,
    output,
    noise,
    oscillators,
    engine,
    tone,
    wind,
    windTone,
    roar,
    roarTone,
    whine,
    turbine,
  };
}
