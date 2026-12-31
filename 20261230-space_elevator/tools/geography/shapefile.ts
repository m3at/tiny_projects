import { readdirSync, readFileSync } from 'node:fs';

export type Point = [number, number];
export type Shape = { properties: Record<string, string>; parts: Point[][] };

/** Reads the points, lines and polygons of a shapefile, with their attributes. */
export function readShapes(directory: string): Shape[] {
  const name = readdirSync(directory).find((file) => file.endsWith('.shp'));
  if (!name) throw new Error(`no shapefile in ${directory}`);
  const shapes = readFileSync(`${directory}/${name}`);
  const table = readFileSync(`${directory}/${name.replace(/shp$/, 'dbf')}`);
  const header = table.readUInt16LE(8);
  const record = table.readUInt16LE(10);
  const fields: { name: string; length: number }[] = [];
  for (let i = 32; table[i] !== 13; i += 32) {
    const name = table.toString('latin1', i, i + 11).replace(/\0.*/s, '');
    fields.push({ name: name.toLowerCase(), length: table[i + 16] ?? 0 });
  }

  const found: Shape[] = [];
  for (let at = 100; at < shapes.length; at += 8 + shapes.readInt32BE(at + 4) * 2) {
    const content = at + 8;
    let field = header + found.length * record + 1;
    const properties: Record<string, string> = {};
    for (const { name, length } of fields) {
      properties[name] = table
        .toString('utf8', field, field + length)
        .replace(/\0/g, '')
        .trim();
      field += length;
    }
    const point = (i: number): Point => [shapes.readDoubleLE(i), shapes.readDoubleLE(i + 8)];
    const type = shapes.readInt32LE(content);
    const parts: Point[][] = [];
    if (type === 1) parts.push([point(content + 4)]);
    if (type === 3 || type === 5) {
      const count = shapes.readInt32LE(content + 36);
      const points = shapes.readInt32LE(content + 40);
      const start = (part: number) =>
        part < count ? shapes.readInt32LE(content + 44 + 4 * part) : points;
      for (let part = 0; part < count; part++) {
        const ring: Point[] = [];
        for (let i = start(part); i < start(part + 1); i++) {
          ring.push(point(content + 44 + 4 * count + 16 * i));
        }
        parts.push(ring);
      }
    }
    found.push({ properties, parts });
  }
  return found;
}
