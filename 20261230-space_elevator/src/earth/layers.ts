import { ANCHOR_LONGITUDE, RIM_KM } from './geography.ts';

/**
 * The maps of the planet, nested from coarse to fine: centre and half width in kilometres on the plane of
 * geography.ts. The third covers Arabia to Indochina, the fourth the Maldives and the tip of India.
 */
export const LAYERS = [
  { x: 0, y: 0, half: 10240 },
  { x: 0, y: 300, half: 3400 },
  { x: 250, y: 1900, half: 1750 },
  { x: 0, y: 480, half: 640 },
  { x: -10, y: 110, half: 200 },
] as const;
/** Only the first ones have relief and lamps. */
export const RELIEF_LAYERS = 3;
/** Weather. The last of these maps stays as it is, and has its own texture. */
export const WEATHER_LAYERS = [
  { x: 0, y: 0, half: 10240 },
  { x: 0, y: 500, half: 2400 },
  { x: 0, y: 0, half: 300 },
] as const;
/** Half the width of the picture of all clouds, which is for the view from far out and lies behind the maps above. */
const PLANET_KM = 9400;
/** Metres above the sea from which on that picture begins to show: just above the climber's first night. */
export const PLANET_FROM = 1.75e6;
/** Kilometres that 1 stands for in the maps of the weather where they have the heights of clouds. */
const HIGHEST_CLOUD = 17;
/** Texels across the maps of land and weather, and voxels across the clouds around the anchor. */
export const SIZES = { ground: 2048, weather: 1792, cumulus: 256 };
/** For devices with little memory: about 110 MB instead of 420. */
export const SMALL_SIZES = { ground: 1024, weather: 896, cumulus: 128 };
/**
 * Tiles across a map of the weather. One is drawn with each image while that changes, or two where images are slow, as
 * a whole map takes a quarter of a second.
 */
export const WEATHER_TILES = 8;

/** Sizes of the tiles of waves in metres, which never line up. */
export const WAVE_LENGTHS = [1270, 211, 37] as const;
export const WAVE_CONSTANTS = `const WAVE_LENGTHS = array(${WAVE_LENGTHS.map((x) => x.toFixed(1)).join(', ')});`;

const table = (name: string, layers: readonly { x: number; y: number; half: number }[]) =>
  `const ${name} = array(${layers.map(({ x, y, half }) => `vec3f(${x}, ${y}, ${half})`).join(', ')});
const ${name}_COUNT = ${layers.length};`;

export const LAYER_CONSTANTS = `
${table('LAYERS', LAYERS)}
${table('WEATHER_LAYERS', WEATHER_LAYERS)}
const RELIEF_LAYERS = ${RELIEF_LAYERS};
const PLANET_KM = ${PLANET_KM}.0;
const PLANET_LAYER = ${WEATHER_LAYERS.length - 1};
/// Kilometres above which only towers matter to clearAt: more than the crown of any low cloud.
const CLEAR_ABOVE = 4.1;
const RIM_KM = ${RIM_KM}.0;
const PLANET_FROM = ${PLANET_FROM}.0;
const HIGHEST_CLOUD = ${HIGHEST_CLOUD}.0;
const ANCHOR_LONGITUDE = ${ANCHOR_LONGITUDE};
`;
