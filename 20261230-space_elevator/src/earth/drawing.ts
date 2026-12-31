import { ATOLLS } from './atolls.ts';
import { type Geography, KINDS, type Position, toMap } from './geography.ts';

/** Metres that the brightest value of a height region stands for. */
const HIGHEST = 8000;

export type Layer = { x: number; y: number; half: number };

/** A canvas over a layer, in kilometres with y north, read back as bytes. */
function draw(
  { x, y, half }: Layer,
  size: number,
  paint: (c: OffscreenCanvasRenderingContext2D, texel: number) => void,
) {
  const canvas = new OffscreenCanvas(size, size);
  const context = canvas.getContext('2d', { willReadFrequently: true });
  if (!context) throw new Error('no canvas to draw maps on');
  context.fillStyle = '#000';
  context.fillRect(0, 0, size, size);
  const scale = size / (2 * half);
  context.setTransform(scale, 0, 0, -scale, (half - x) * scale, (half + y) * scale);
  context.lineJoin = 'round';
  context.lineCap = 'round';
  paint(context, 1 / scale);
  return context.getImageData(0, 0, size, size).data;
}

function trace(c: OffscreenCanvasRenderingContext2D, lines: Position[][]) {
  c.beginPath();
  for (const line of lines) {
    line.forEach(([x, y], i) => {
      if (i === 0) c.moveTo(x, y);
      else c.lineTo(x, y);
    });
  }
}

/** The corners around some points, in order. */
function hull(points: Position[]): Position[] {
  const sorted = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const half = (line: Position[]) => {
    const kept: Position[] = [];
    for (const [x, y] of line) {
      for (;;) {
        const [a, b] = kept.slice(-2) as [Position?, Position?];
        if (!a || !b || (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) > 0) break;
        kept.pop();
      }
      kept.push([x, y]);
    }
    return kept.slice(0, -1);
  };
  return [...half(sorted), ...half(sorted.reverse())];
}

/** Land in red, rivers and the insides of atolls in green, and the reefs around single islands in blue. */
export function drawCoasts(geography: Geography, layer: Layer, size: number) {
  return draw(layer, size, (c, texel) => {
    c.fillStyle = '#f00';
    // One by one: together, islands would cut holes into what lies around them.
    for (const ring of geography.land) {
      trace(c, [ring]);
      c.fill();
    }
    c.fillStyle = '#000';
    for (const ring of geography.lakes) {
      trace(c, [ring]);
      c.fill();
    }
    c.globalCompositeOperation = 'lighter';
    c.strokeStyle = '#0f0';
    c.lineWidth = Math.max(1.6, texel);
    trace(c, geography.rivers);
    c.stroke();
    // Within their rims where those are known.
    c.fillStyle = '#0f0';
    for (const [longitude, latitude, across, along] of ATOLLS) {
      const [x, y] = toMap(longitude, latitude);
      const reach = Math.max(across, along) * 1.2 + 3;
      const rim = [...geography.reefs, ...geography.land.filter((ring) => ring.length < 16)]
        .filter((line) =>
          line.some(([u, v]) => Math.hypot((u - x) / across, (v - y) / along) < 1.5),
        )
        .flat()
        .filter(([u, v]) => Math.hypot(u - x, v - y) < reach);
      c.beginPath();
      if (rim.length < 6) c.ellipse(x, y, across * 0.9, along * 0.9, 0, 0, 2 * Math.PI);
      else for (const [u, v] of hull(rim)) c.lineTo(u, v);
      c.closePath();
      c.fill();
    }
    c.strokeStyle = '#00f';
    // Every small island there sits on a reef.
    trace(
      c,
      geography.land
        .filter((ring) => ring.length < 16 && Math.hypot(...(ring[0] as Position)) < 1500)
        .map((ring) => [...ring, ring[0] as Position]),
    );
    c.lineWidth = 1.1;
    c.stroke();
  });
}

/** What the regions are like, on the scale of the planet. */
export function drawRegions({ regions, peaks }: Geography, layer: Layer, size: number) {
  const byte = (x: number) => Math.round(Math.max(0, Math.min(1, x)) * 255);
  const heights = draw(layer, size, (c) => {
    for (const { base, peak, outline } of regions) {
      c.fillStyle = `rgb(${byte(base / HIGHEST)} ${byte(peak / HIGHEST)} 0)`;
      trace(c, [outline]);
      c.fill();
    }
    c.globalCompositeOperation = 'lighten';
    for (const { at, height } of peaks) {
      const reach = 25 + height / 200;
      const fade = c.createRadialGradient(...at, 0, ...at, reach);
      fade.addColorStop(
        0,
        `rgb(${byte((0.5 * height) / HIGHEST)} ${byte((1.25 * height) / HIGHEST)} 0)`,
      );
      fade.addColorStop(1, 'rgb(0 0 0 / 0)');
      c.fillStyle = fade;
      c.fillRect(at[0] - reach, at[1] - reach, 2 * reach, 2 * reach);
    }
  });
  const kinds = (...names: string[]) =>
    draw(layer, size, (c) => {
      for (const { kind, outline } of regions) {
        const own = KINDS[kind] as string;
        if (own === 'height') continue;
        c.fillStyle = `rgb(${names.map((name) => (name === own ? 255 : 0)).join(' ')})`;
        trace(c, [outline]);
        c.fill();
      }
    });
  return { heights, ground: kinds('sand', 'rock', 'fields'), wet: kinds('marsh', 'red', 'salt') };
}
