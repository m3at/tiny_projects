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
  /** Waves against a drifting hull, and water that rushes along a fast one. */
  lapping: number;
  rush: number;
  /** Tanks that fill, and that empty. */
  gurgle: number;
  pour: number;
};

/** How an engine sounds without power, and what full power adds. */
type Range = readonly [idle: number, power: number];
type Engine = {
  /** Pitch of the propeller in Hz, and that of the three voices relative to it. */
  pitch: Range;
  harmonics: readonly [number, number, number];
  gain: Range;
  tone: Range;
  /** A turbine or an electric motor. */
  whine: { pitch: Range; gain: Range };
  /** Exhaust, or air that propellers churn. */
  roar: { tone: Range; gain: Range };
};
const SILENT: Range = [0, 0];
const ENGINES: Record<AircraftModel, Engine> = {
  propeller: {
    pitch: [38, 34],
    harmonics: [1, 1.5, 3.01],
    gain: [0.03, 0.07],
    tone: [220, 620],
    whine: { pitch: [900, 1500], gain: SILENT },
    roar: { tone: [130, 260], gain: SILENT },
  },
  // Electric: a soft hum, and a hint of its propeller.
  seaplane: {
    pitch: [62, 48],
    harmonics: [1, 2, 3.01],
    gain: [0.006, 0.02],
    tone: [160, 260],
    whine: { pitch: [190, 270], gain: [0.002, 0.01] },
    roar: { tone: [300, 500], gain: [0, 0.012] },
  },
  // Two turboprops that are not quite in step, so they beat against each other.
  scooper: {
    pitch: [34, 12],
    harmonics: [1, 2.03, 1.015],
    gain: [0.05, 0.14],
    tone: [230, 560],
    whine: { pitch: [900, 700], gain: [0.0008, 0.0015] },
    roar: { tone: [150, 260], gain: [0.03, 0.16] },
  },
  jet: {
    pitch: [38, 34],
    harmonics: [1, 1.5, 3.01],
    gain: SILENT,
    tone: [220, 620],
    whine: { pitch: [900, 1500], gain: [0.004, 0.006] },
    roar: { tone: [130, 260], gain: [0.05, 0.28] },
  },
};

/**
 * Noise that never stops: how it is filtered, how loud it gets, the pace and depth of its swells, and the
 * seconds in which it follows.
 */
const BEDS: Record<
  keyof Ambience,
  { filter: BiquadFilterOptions; gain: number; pace: number; depth: number; lag?: number }
> = {
  surf: { filter: { type: 'lowpass', frequency: 750 }, gain: 0.3, pace: 0.13, depth: 0.55 },
  rain: { filter: { type: 'highpass', frequency: 1500 }, gain: 0.09, pace: 0.4, depth: 0.2 },
  gale: { filter: { type: 'bandpass', frequency: 270, Q: 2.5 }, gain: 0.9, pace: 0.21, depth: 0.5 },
  rumble: { filter: { type: 'lowpass', frequency: 75, Q: 2 }, gain: 1.6, pace: 0.7, depth: 0.4 },
  lapping: { filter: { type: 'bandpass', frequency: 420 }, gain: 0.12, pace: 0.55, depth: 0.8 },
  rush: {
    filter: { type: 'bandpass', frequency: 600, Q: 0.6 },
    gain: 0.24,
    pace: 2.1,
    depth: 0.25,
    lag: 0.12,
  },
  gurgle: {
    filter: { type: 'bandpass', frequency: 340, Q: 5 },
    gain: 1.6,
    pace: 6.5,
    depth: 0.75,
    lag: 0.2,
  },
  pour: {
    filter: { type: 'lowpass', frequency: 620 },
    gain: 0.55,
    pace: 3.7,
    depth: 0.2,
    lag: 0.12,
  },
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

/** How much of an engine's overtones a small speaker gets on top. */
const BUZZ = 2.5;
/** Of thunder up close. */
const LOUDNESS = 1.1;
/** Of the hardest landing on water, and the speed in m/s that makes one. */
const SPLASH = { loudness: 0.7, hard: 5 };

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
    // Safari has a third state, after a phone call for example.
    if (this.enabled !== (context.state === 'running')) {
      (this.enabled ? context.resume() : context.suspend()).catch(() => {});
    }
    const now = context.currentTime;
    const set = (parameter: AudioParam, value: number, lag = 0.15) =>
      parameter.setTargetAtTime(value, now, lag);
    const jet = model === 'jet';

    const sound = ENGINES[model];
    const at = ([idle, more]: Range) => idle + power * more;
    const pitch = at(sound.pitch) + speed * 0.05;
    oscillators.forEach((oscillator, i) => {
      set(oscillator.frequency, pitch * (sound.harmonics[i] ?? 1), 0.12);
    });
    set(engine.gain, at(sound.gain));
    set(tone.frequency, at(sound.tone));

    set(turbine.frequency, at(sound.whine.pitch), 0.5);
    set(whine.gain, at(sound.whine.gain));
    set(roar.gain, at(sound.roar.gain) + afterburner * 0.26, 0.25);
    set(roarTone.frequency, at(sound.roar.tone) + afterburner * 240, 0.3);

    set(wind.gain, Math.min((speed / 200) ** 2, 1.4) * (jet ? 0.1 : 0.16), 0.2);
    set(windTone.frequency, 250 + Math.min(speed, 500) * 4, 0.2);

    for (const name of BED_NAMES) {
      const { gain, lag = 0.6 } = BEDS[name];
      set(beds[name].gain, ambience[name] * gain, lag);
    }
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

  /** A hull that meets the water at some speed in m/s. */
  splash(speed: number) {
    if (this.#graph?.context.state !== 'running') return;
    const { context, noise, output } = this.#graph;
    const now = context.currentTime;
    const force = Math.min(speed / SPLASH.hard, 1);
    const source = new AudioBufferSourceNode(context, { buffer: noise });
    const tone = new BiquadFilterNode(context, { type: 'lowpass', frequency: 500 + 1800 * force });
    tone.frequency.setTargetAtTime(260, now, 0.15 + 0.25 * force);
    const level = new GainNode(context, { gain: 0 });
    level.gain.setTargetAtTime(SPLASH.loudness * force ** 0.8, now, 0.008);
    level.gain.setTargetAtTime(0, now + 0.05, 0.08 + 0.3 * force);
    source.connect(tone).connect(level).connect(output);
    source.start(now, Math.random() * (noise.duration / 2));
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
  // The speaker of a phone plays little below 400 Hz, where most of an engine is. It gets more of the overtones.
  const buzz = new BiquadFilterNode(context, { type: 'bandpass', frequency: 800, Q: 0.7 });
  const small = matchMedia('(pointer: coarse)').matches;
  buzz.connect(new GainNode(context, { gain: small ? BUZZ : 0 })).connect(engine);
  const voices = [
    { type: 'sawtooth', gain: 0.6 },
    { type: 'triangle', gain: 0.5 },
    { type: 'sawtooth', gain: 0.12 },
  ] as const;
  const oscillators = voices.map(({ type, gain }) => {
    const oscillator = new OscillatorNode(context, { type });
    const voice = oscillator.connect(new GainNode(context, { gain }));
    voice.connect(tone);
    voice.connect(buzz);
    oscillator.start();
    return oscillator;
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
    // Two that never line up, or it would tick like a clock.
    for (const frequency of [pace, 1.62 * pace]) {
      const waves = new OscillatorNode(context, { frequency });
      waves.connect(new GainNode(context, { gain: depth / 2 })).connect(swell.gain);
      waves.start();
    }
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
