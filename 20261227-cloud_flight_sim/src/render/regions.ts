import { clamp } from '../math.ts';
/** Where in the image to draw what is rare: arches and volcanoes, whose code slows down every pixel. */

import type { Vec3 } from '../linear/vec3.ts';
import * as vec3 from '../linear/vec3.ts';
import { archesOf, craterOf, type Island, islandsAround } from './islands.ts';
import type { View } from './renderer.ts';

/** Half the edges in metres of a box around the middle of an arch at sea level, with its mirror image. */
const ARCH = [190, 110, 190] as const;
/** Light that comes in lower than this reaches the sea nowhere near them. */
const LOWEST_LIGHT = 0.03;
/** The glow of lava on what is around it, and the fumes that drift, end this far beyond the flows. */
const FUMES = 400;
/** Seconds for which the wind carries the fumes along, and how high they rise, both as in volcano.wgsl. */
const DRIFT = 24;
const RISE = 600;
/** Around the boxes, as a share of the image: for its jitter, and for waves, which spread reflections. */
const MARGIN = 0.02;
/** Metres ahead of the camera from which on anything counts. */
const NEAR = 1;

/** Middle and half the edges in world space, and how far everything in it is cast by the light. */
export type Box = { at: Vec3; extent: Readonly<Vec3>; cast?: Vec3 };
/** Left, top, right and bottom as shares of the image. */
export type Region = [number, number, number, number];

/** Those of the karst nearest to a world position. */
export function archesAround(x: number, z: number) {
  const [karst] = islandsAround(x, z, 2)
    .filter(({ kind }) => kind === 'karst')
    .sort((a, b) => Math.hypot(a.x - x, a.z - z) - Math.hypot(b.x - x, b.z - z));
  return karst ? archesOf(karst) : [];
}

/** Boxes around what takes the full shader. */
export function rareAround(
  [x, , z]: View['position'],
  light: Vec3,
  wind: number,
  volcano?: Island,
): Box[] {
  // Light that enters an arch at the top meets the sea this far on.
  const cast = vec3.scale(light, -ARCH[1] / Math.max(light[1], LOWEST_LIGHT));
  const boxes: Box[] = archesAround(x, z).map((arch) => ({
    at: [arch.x, 0, arch.z],
    extent: ARCH,
    cast,
  }));
  const crater = volcano && craterOf(volcano);
  if (crater) {
    const across = volcano.radius + FUMES + DRIFT * wind;
    const up = crater.rim + RISE;
    boxes.push({ at: [volcano.x, 0, volcano.z], extent: [across, up, across] });
  }
  return boxes;
}

/** The part of an image with an aspect ratio that a box may show in. */
export function regionOf(
  { position, right, up, forward, fov }: View,
  aspect: number,
  { at, extent, cast = [0, 0, 0] }: Box,
): Region | undefined {
  const tan = Math.tan(fov / 2);
  const middle = vec3.subtract(at, position);
  const points = Array.from({ length: 16 }, (_, i) => {
    const corner = extent.map((e, k) => ((i >> k) % 2 ? e : -e)) as Vec3;
    return vec3.addScaled(vec3.add(middle, corner), cast, i >> 3);
  });
  const ahead = (p: Vec3) => vec3.dot(p, forward) - NEAR;
  // What lies ahead of the camera ends where the lines between the points pass it.
  const seen = points.flatMap((p) => {
    if (ahead(p) >= 0) return [p];
    return points
      .filter((q) => ahead(q) > 0)
      .map((q) => vec3.lerp(p, q, ahead(p) / (ahead(p) - ahead(q))));
  });
  if (!seen.length) return undefined;
  const across = seen.map((p) => vec3.dot(p, right) / (2 * tan * aspect * vec3.dot(p, forward)));
  const down = seen.map((p) => -vec3.dot(p, up) / (2 * tan * vec3.dot(p, forward)));
  const region: Region = [
    clamp(0.5 + Math.min(...across) - MARGIN),
    clamp(0.5 + Math.min(...down) - MARGIN),
    clamp(0.5 + Math.max(...across) + MARGIN),
    clamp(0.5 + Math.max(...down) + MARGIN),
  ];
  return region[0] < region[2] && region[1] < region[3] ? region : undefined;
}

/** Splits an image of `width` by `height` pixels into rectangles that are within any of the regions or outside of all. */
export function partition(regions: Region[], width: number, height: number) {
  const pixels = regions.map(([left, top, right, bottom]) => [
    Math.floor(left * width),
    Math.floor(top * height),
    Math.ceil(right * width),
    Math.ceil(bottom * height),
  ]) as Region[];
  const cuts = (k: number, end: number) =>
    [...new Set([0, end, ...pixels.flatMap((p) => [p[k], p[k + 2]] as number[])])].sort(
      (a, b) => a - b,
    );
  const columns = cuts(0, width);
  const parts: { within: boolean; at: Region }[] = [];
  const rows = cuts(1, height);
  rows.slice(1).forEach((bottom, i) => {
    const top = rows[i] as number;
    let last: (typeof parts)[number] | undefined;
    columns.slice(1).forEach((right, j) => {
      const left = columns[j] as number;
      const within = pixels.some(
        ([x0, y0, x1, y1]) => left >= x0 && right <= x1 && top >= y0 && bottom <= y1,
      );
      if (last?.within === within) {
        last.at[2] = right;
      } else {
        last = { within, at: [left, top, right, bottom] };
        parts.push(last);
      }
    });
  });
  return parts;
}
