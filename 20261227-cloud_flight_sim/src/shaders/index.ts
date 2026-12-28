import { DIALS, LAMPS } from '../cockpit/trainer.ts';
import { BOLT_SEGMENTS, MAX_SHAFTS } from '../render/storm.ts';
import { SPOUTS } from '../render/tempest.ts';
import {
  SPRAY,
  TRAIL_PIECES,
  TRAIL_POINTS,
  TRAIL_STRIDE,
  WAKE,
  WAKE_LIFE,
  WAKE_REACH,
  WASH_ALTITUDE,
} from '../render/trail.ts';
import { Substance } from '../render/world-mesh.ts';
import adapt from './adapt.wgsl?raw';
import aircraft from './aircraft.wgsl?raw';
import ambient from './ambient.wgsl?raw';
import approach from './approach.wgsl?raw';
import arches from './arches.wgsl?raw';
import archesBake from './arches_bake.wgsl?raw';
import ash from './ash.wgsl?raw';
import atmosphere from './atmosphere.wgsl?raw';
import atmosphereLuts from './atmosphere_luts.wgsl?raw';
import brick from './brick.wgsl?raw';
import canopy from './canopy.wgsl?raw';
import cloudBounds from './cloud_bounds.wgsl?raw';
import cloudCover from './cloud_cover.wgsl?raw';
import cloudGenerate from './cloud_generate.wgsl?raw';
import cloudLight from './cloud_light.wgsl?raw';
import cloudMarch from './cloud_march.wgsl?raw';
import cloudResolve from './cloud_resolve.wgsl?raw';
import cloudWake from './cloud_wake.wgsl?raw';
import clouds from './clouds.wgsl?raw';
import cockpit from './cockpit.wgsl?raw';
import contrails from './contrails.wgsl?raw';
import downpour from './downpour.wgsl?raw';
import frame from './frame.wgsl?raw';
import glow from './glow.wgsl?raw';
import hash from './hash.wgsl?raw';
import highClouds from './high_clouds.wgsl?raw';
import hud from './hud.wgsl?raw';
import instance from './instance.wgsl?raw';
import islands from './islands.wgsl?raw';
import lamps from './lamps.wgsl?raw';
import land from './land.wgsl?raw';
import landTiles from './land_tiles.wgsl?raw';
import nightSky from './night_sky.wgsl?raw';
import noise from './noise.wgsl?raw';
import ocean from './ocean.wgsl?raw';
import oceanWaves from './ocean_waves.wgsl?raw';
import panel from './panel.wgsl?raw';
import phenomena from './phenomena.wgsl?raw';
import post from './post.wgsl?raw';
import probe from './probe.wgsl?raw';
import rareSky from './rare_sky.wgsl?raw';
import reflections from './reflections.wgsl?raw';
import scatter from './scatter.wgsl?raw';
import scattering from './scattering.wgsl?raw';
import spray from './spray.wgsl?raw';
import surf from './surf.wgsl?raw';
import surface from './surface.wgsl?raw';
import tempest from './tempest.wgsl?raw';
import tempestBake from './tempest_bake.wgsl?raw';
import tempestMarch from './tempest_march.wgsl?raw';
import tempestShadow from './tempest_shadow.wgsl?raw';
import terrain from './terrain.wgsl?raw';
import terrainGenerate from './terrain_generate.wgsl?raw';
import trail from './trail.wgsl?raw';
import volcano from './volcano.wgsl?raw';
import wake from './wake.wgsl?raw';
import waterspouts from './waterspouts.wgsl?raw';
import weather from './weather.wgsl?raw';
import world from './world.wgsl?raw';

/** Tile sizes of the ocean cascades in metres; mutually irregular so repeats never line up. */
export const WAVE_LENGTHS = [1270, 211, 37] as const;
const waveConstants = `const WAVE_LENGTHS = array(${WAVE_LENGTHS.map((l) => l.toFixed(1)).join(', ')});`;

const trailShader = [
  `const TRAIL_POINTS = ${TRAIL_POINTS}u;`,
  `const TRAIL_PIECES = ${TRAIL_PIECES}u;`,
  `const TRAIL_STRIDE = ${TRAIL_STRIDE.toFixed(1)};`,
  `const WASH_ALTITUDE = ${WASH_ALTITUDE.toFixed(1)};`,
  trail,
  lamps,
].join('\n');

const sprayConstants = [
  `const SPRAY_SECONDS = ${SPRAY.seconds.toFixed(1)};`,
  `const SPRAY_SPACING = ${SPRAY.spacing.toFixed(1)};`,
  `const SPRAY_PUFFS = ${SPRAY.puffs}u;`,
].join('\n');

const phenomenaShader = `const MAX_SHAFTS = ${MAX_SHAFTS}u;
const BOLT_SEGMENTS = ${BOLT_SEGMENTS}u;
const MAX_SPOUTS = ${SPOUTS.length}u;
${phenomena}
${waterspouts}
${downpour}`;

const cloudWakeShader = [
  `const WAKE_POINTS = ${WAKE.points}u;`,
  `const WAKE_RUNS = ${WAKE.runs}u;`,
  `const WAKE_RUN = ${WAKE.run}u;`,
  `const WAKE_LIFE = ${WAKE_LIFE.toFixed(1)};`,
  `const WAKE_REACH = ${WAKE_REACH.toFixed(1)};`,
  cloudWake,
].join('\n');

const dials = Object.values(DIALS).map(({ at, radius }) => `vec3f(${at.join(', ')}, ${radius})`);
const panelConstants = [
  `const DIAL_COUNT = ${dials.length};`,
  `const DIALS = array(${dials.join(', ')});`,
  `const LAMPS = array(${LAMPS.map(({ at }) => `vec2f(${at.join(', ')})`).join(', ')});`,
].join('\n');

const program = (...chunks: string[]) => chunks.join('\n');

/** Complete WGSL modules. `network` is the generated scattering network (see model/network.ts). */
export const frameShader = frame;
export const hudShader = program(cockpit, hud);
export const panelShader = program(cockpit, panelConstants, panel);
const noiseShader = noise.concat('\n', '@group(0) @binding(2) var linearRepeat: sampler;');
export const landTilesShader = program(noiseShader, landTiles);
const nothingAbove = 'fn depthsAbove(c: vec3f) -> vec3f { return vec3f(0.0); }';
const volumeOut = '@group(0) @binding(14) var volumeOut: texture_storage_3d<rgba16float, write>;';
/** All that fills volumes, except for those of the great storm. */
export const volumesShader = program(
  frame,
  ambient,
  clouds,
  atmosphere,
  volumeOut,
  atmosphereLuts,
  noise,
  brick,
  hash,
  cloudGenerate,
  nothingAbove,
  cloudLight,
  arches,
  archesBake,
);
/** Fills those, and lights the clouds below it. */
export const tempestVolumesShader = program(
  frame,
  clouds,
  tempest,
  volumeOut,
  hash,
  tempestBake,
  brick,
  tempestShadow,
  cloudLight,
);
const archipelago = program(frame, terrain, brick, hash, arches, islands, volcano, terrainGenerate);
/** What works on layers of textures. */
export const layersShader = program(archipelago, waveConstants, oceanWaves, noise, landTiles);
export const terrainGenerateShader = archipelago;
export const approachShader = program(frame, terrain, volcano, approach);
export const probeShader = program(frame, clouds, terrain, arches, probe);
export const cloudBoundsShader = program(frame, clouds, trailShader, cloudWakeShader, cloudBounds);
export const cloudCoverShader = program(frame, clouds, cloudCover);
export const cloudResolveShader = program(frame, clouds, cloudResolve);
export const adaptShader = program(frame, adapt);
export const weatherShader = program(frame, ambient, atmosphere, clouds, phenomenaShader, weather);
export const postShader = program(frame, ambient, atmosphere, clouds, phenomenaShader, post);
export const canopyShader = program(postShader, canopy);

export const aircraftShader = program(
  frame,
  ambient,
  atmosphere,
  clouds,
  terrain,
  arches,
  land,
  trailShader,
  aircraft,
);
export const reflectionsShader = program(frame, ambient, atmosphere, clouds, reflections);
export const contrailShader = program(aircraftShader, contrails);

export const sprayShader = program(
  frame,
  ambient,
  atmosphere,
  clouds,
  terrain,
  arches,
  trailShader,
  wake,
  sprayConstants,
  spray,
);

/** Trees, and whatever else stands on the ground. */
export const scatterShader = program(
  frame,
  atmosphere,
  clouds,
  hash,
  terrain,
  arches,
  instance,
  scatter,
);
export const worldShader = program(
  ...Object.entries(Substance).map(([name, id]) => `const ${name.toUpperCase()} = ${id}u;`),
  frame,
  ambient,
  atmosphere,
  clouds,
  terrain,
  instance,
  world,
);

export const glowShader = program(worldShader, waveConstants, ocean, glow);

/** Everything needed to evaluate light scattering inside the clouds. */
export const scatteringShader = (network: string) =>
  program(frame, ambient, atmosphere, clouds, network, scattering);
export const cloudMarchShader = (network: string) =>
  program(scatteringShader(network), trailShader, cloudWakeShader, cloudBounds, cloudMarch);
export const ashShader = program(frame, ambient, atmosphere, clouds, volcano, ash);
export const tempestMarchShader = program(scatteringShader(''), tempest, tempestMarch);
export const surfaceShader = (network: string) =>
  program(
    scatteringShader(network),
    waveConstants,
    terrain,
    arches,
    volcano,
    trailShader,
    surf,
    wake,
    nightSky,
    ocean,
    land,
    phenomenaShader,
    cloudCover,
    highClouds,
    rareSky,
    surface,
  );

/**
 * `surfaceShader` while there is no great storm, for where neither arches nor lava show (regions.ts), as what
 * is rare slows down every pixel.
 */
export const plainSurfaceShader = (network: string) =>
  surfaceShader(network)
    .replaceAll('frame.tempest.w', 'NEVER')
    .replace(/(EVERYTHING ?= ?)true/, '$1false')
    .concat('\nconst NEVER: f32 = 0.0;');
