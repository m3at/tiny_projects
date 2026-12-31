import frame from '../shaders/frame.wgsl?raw';
import surroundings from '../shaders/surroundings.wgsl?raw';
import air from './air.wgsl?raw';
import airTables from './air_tables.wgsl?raw';
import backdrop from './backdrop.wgsl?raw';
import cirrus from './cirrus.wgsl?raw';
import clearance from './clearance.wgsl?raw';
import cloudNoise from './cloud_noise.wgsl?raw';
import clouds from './clouds.wgsl?raw';
import cumulus from './cumulus.wgsl?raw';
import cumulusBake from './cumulus_bake.wgsl?raw';
import cumulusMarch from './cumulus_march.wgsl?raw';
import fairWeather from './fair_weather.wgsl?raw';
import fleece from './fleece.wgsl?raw';
import groundBake from './ground_bake.wgsl?raw';
import { HERO_CONSTANTS } from './heroes.ts';
import { LAYER_CONSTANTS, WAVE_CONSTANTS } from './layers.ts';
import meteor from './meteor.wgsl?raw';
import noise from './noise.wgsl?raw';
import plane from './plane.wgsl?raw';
import planet from './planet.wgsl?raw';
import planetBake from './planet_bake.wgsl?raw';
import sea from './sea.wgsl?raw';
import storms from './storms.wgsl?raw';
import surface from './surface.wgsl?raw';
import veils from './veils.wgsl?raw';
import villages from './villages.wgsl?raw';
import waves from './waves.wgsl?raw';
import weather from './weather.wgsl?raw';
import weatherBake from './weather_bake.wgsl?raw';

const join = (...parts: string[]) => parts.join('\n');

/** What air, clouds and the Earth do to light, for every shader. Needs frame.wgsl before it. */
export const airShader = join(cumulus, air);
/** Needs frame.wgsl, celestial.wgsl and `airShader` before it. */
export const backdropShader = join(
  LAYER_CONSTANTS,
  WAVE_CONSTANTS,
  surroundings,
  plane,
  weather,
  cumulusMarch,
  storms,
  veils,
  cirrus,
  clouds,
  planet,
  fleece,
  sea,
  surface,
  meteor,
  villages,
  backdrop,
);

export const airTableShader = join(frame, airShader, airTables);
export const noiseShader = join(frame, cloudNoise);
export const groundShader = join(frame, LAYER_CONSTANTS, plane, noise, groundBake);
export const weatherShader = join(
  frame,
  LAYER_CONSTANTS,
  plane,
  noise,
  fairWeather,
  groundBake,
  clearance,
  weatherBake,
  planetBake,
);
export const waveShader = join(frame, WAVE_CONSTANTS, waves);
export const cumulusShader = join(
  frame,
  plane,
  noise,
  fairWeather,
  cumulus,
  HERO_CONSTANTS,
  clearance,
  cumulusBake,
);
