import { PANELS, type PanelName } from '../cockpit/panels.ts';
import adapt from './adapt.wgsl?raw';
import aircraft from './aircraft.wgsl?raw';
import airframe from './airframe.wgsl?raw';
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
import { constants } from './constants.ts';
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
import livery from './livery.wgsl?raw';
import liveryScooper from './livery_scooper.wgsl?raw';
import liverySeaplane from './livery_seaplane.wgsl?raw';
import nightSky from './night_sky.wgsl?raw';
import noise from './noise.wgsl?raw';
import nothingAbove from './nothing_above.wgsl?raw';
import ocean from './ocean.wgsl?raw';
import oceanWaves from './ocean_waves.wgsl?raw';
import panel from './panel.wgsl?raw';
import panelPropeller from './panel_propeller.wgsl?raw';
import panelScooper from './panel_scooper.wgsl?raw';
import panelSeaplane from './panel_seaplane.wgsl?raw';
import phenomena from './phenomena.wgsl?raw';
import post from './post.wgsl?raw';
import probe from './probe.wgsl?raw';
import rareSky from './rare_sky.wgsl?raw';
import reflections from './reflections.wgsl?raw';
import scatter from './scatter.wgsl?raw';
import scattering from './scattering.wgsl?raw';
import sea from './sea.wgsl?raw';
import splash from './splash.wgsl?raw';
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

const panelTrims: Record<PanelName, string> = {
  propeller: panelPropeller,
  seaplane: panelSeaplane,
  scooper: panelScooper,
};
const panelConstants = (name: PanelName) => {
  const { dials, lamps } = PANELS[name];
  const circles = dials.map(({ at, radius }) => `vec3f(${at.join(', ')}, ${radius})`);
  return [
    `const DIAL_COUNT = ${dials.length};`,
    `const DIALS = array(${circles.join(', ')});`,
    `const LAMP_COUNT = ${lamps.length};`,
    `const LAMPS = array(${lamps.map(({ at }) => `vec2f(${at.join(', ')})`).join(', ')});`,
  ].join('\n');
};

const program = (...chunks: string[]) => [constants, ...chunks].join('\n');

const trailShader = [trail, lamps].join('\n');
const phenomenaShader = [phenomena, waterspouts, downpour].join('\n');

/** Complete WGSL modules. `network` is the generated scattering network (see model/network.ts). */
export const frameShader = frame;
export const hudShader = program(cockpit, hud);
export const panelShader = (name: PanelName) =>
  program(cockpit, panelConstants(name), panel, panelTrims[name]);
export const landTilesShader = program(frame, noise, landTiles);
/** All that fills volumes, except for those of the great storm. */
export const volumesShader = program(
  frame,
  ambient,
  clouds,
  atmosphere,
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
  hash,
  tempestBake,
  brick,
  tempestShadow,
  cloudLight,
);
const archipelago = program(frame, terrain, brick, hash, arches, islands, volcano, terrainGenerate);
/** What works on layers of textures. */
export const layersShader = program(archipelago, oceanWaves, noise, landTiles);
export const terrainGenerateShader = archipelago;
export const approachShader = program(frame, terrain, volcano, approach);
export const probeShader = program(frame, clouds, terrain, arches, sea, probe);
export const cloudBoundsShader = program(frame, clouds, trailShader, cloudWake, cloudBounds);
export const cloudCoverShader = program(frame, clouds, cloudCover);
export const cloudResolveShader = program(frame, clouds, cloudResolve);
export const adaptShader = program(frame, adapt);
export const weatherShader = program(frame, ambient, atmosphere, clouds, phenomenaShader, weather);
export const postShader = program(
  frame,
  ambient,
  atmosphere,
  clouds,
  airframe,
  phenomenaShader,
  post,
);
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
  livery,
  liverySeaplane,
  liveryScooper,
  airframe,
  sea,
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
  airframe,
  wake,
  spray,
);

/** The first instances are clots off the hull, then come lumps of a load of water. */
export const SPLASH = { clots: 900, lumps: 2600 } as const;
const splashConstants = `const CLOTS = ${SPLASH.clots}u;
const LUMPS = ${SPLASH.lumps}u;`;
export const splashShader = program(
  frame,
  ambient,
  atmosphere,
  clouds,
  terrain,
  trailShader,
  airframe,
  spray,
  splashConstants,
  splash,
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
export const worldShader = program(frame, ambient, atmosphere, clouds, terrain, instance, world);

export const glowShader = program(worldShader, sea, ocean, glow);

/** Everything needed to evaluate light scattering inside the clouds. */
export const scatteringShader = (network: string) =>
  program(frame, ambient, atmosphere, clouds, network, scattering);
export const cloudMarchShader = (network: string) =>
  program(scatteringShader(network), trailShader, cloudWake, cloudBounds, cloudMarch);
export const ashShader = program(frame, ambient, atmosphere, clouds, volcano, ash);
export const tempestMarchShader = program(scatteringShader(''), tempest, tempestMarch);
export const surfaceShader = (network: string) =>
  program(
    scatteringShader(network),
    sea,
    terrain,
    arches,
    volcano,
    trailShader,
    airframe,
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
export const closeSurfaceShader = (network: string) =>
  surfaceShader(network).replace(/(EVERYTHING ?= ?)true/, '$1false');

/** The same for a camera that is too high up to see the fine detail of the sea. */
export const plainSurfaceShader = (network: string) =>
  closeSurfaceShader(network).replace(/(CLOSE ?= ?)true/, '$1false');
