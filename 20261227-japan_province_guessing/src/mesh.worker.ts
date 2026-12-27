import Delaunator from 'delaunator'
import { coastSpan, project, type Point, type Shape } from './geo'

const n = 2048
let dem: Uint8ClampedArray
function height(x: number, y: number) {
  const u = ((x / 0.8 + 15) * n) / 24 - 0.5,
    v = ((9 - y) * n) / 22 - 0.5
  const i = Math.floor(u),
    j = Math.floor(v),
    a = u - i,
    b = v - j,
    k = (i + n * j) * 4
  return (
    16 *
    ((dem[k] * (1 - a) + dem[k + 4] * a) * (1 - b) +
      (dem[k + 4 * n] * (1 - a) + dem[k + 4 * n + 4] * a) * b)
  )
}
function inside(x: number, y: number, ring: Point[]) {
  let hit = false
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [a, b] = ring[i],
      [c, d] = ring[j]
    if (b > y != d > y && x < ((c - a) * (y - b)) / (d - b) + a) hit = !hit
  }
  return hit
}
let seed = 1234
const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647
function build({ id, rings }: Shape) {
  const vertices: number[] = [],
    indices: number[] = [],
    lines: number[] = [],
    walls: number[] = [],
    grove: number[] = []
  for (const ring of rings) {
    const p: Point[] = []
    let top = -100,
      bottom = 100
    for (let i = 1; i < ring.length; i++) {
      const [x, y] = ring[i - 1],
        [u, v] = ring[i]
      top = Math.max(top, y)
      bottom = Math.min(bottom, y)
      const count = Math.ceil(Math.hypot(u - x, v - y) / 0.016)
      for (let j = 0; j < count; j++) p.push([x + ((u - x) * j) / count, y + ((v - y) * j) / count])
    }
    if (p.length < 3) continue
    const boundary = p.length,
      offset = vertices.length / 3
    const step = 0.018
    // Scanline spans keep dense interior sampling independent of coastline complexity.
    for (let y = bottom + step / 2; y < top; y += step) {
      const crosses: number[] = []
      for (let i = 1; i < ring.length; i++) {
        const [a, b] = ring[i - 1],
          [c, d] = ring[i]
        if (b > y != d > y) crosses.push(a + ((c - a) * (y - b)) / (d - b))
      }
      crosses.sort((a, b) => a - b)
      for (let j = 0; j < crosses.length; j += 2)
        for (let x = crosses[j] + step * (0.3 + rand()); x < crosses[j + 1] - 0.003; x += step)
          p.push([x, y + (rand() - 0.5) * 0.006])
    }
    const tris = Delaunator.from(p).triangles
    for (let i = 0; i < tris.length; i += 3) {
      const a = tris[i],
        b = tris[i + 1],
        c = tris[i + 2]
      if (a < boundary || b < boundary || c < boundary) {
        const x = (p[a][0] + p[b][0] + p[c][0]) / 3,
          y = (p[a][1] + p[b][1] + p[c][1]) / 3
        if (!inside(x, y, ring)) continue
      }
      indices.push(offset + c, offset + b, offset + a)
    }
    for (const [x, y] of p) {
      const h = height(x, y) || 0
      vertices.push(x, y, 0.16 + h * 0.000172)
      if (h > 130 && h < 690 && rand() < 0.0045) {
        // Plant in groups along foothills. Keep all roots within the same ring.
        for (let j = 0; j < 5; j++) {
          const u = x + (rand() - 0.5) * 0.117,
            v = y + (rand() - 0.5) * 0.07
          if (inside(u, v, ring))
            grove.push(u, v, 0.16 + height(u, v) * 0.000172, 0.049 + rand() * 0.079)
        }
      }
    }
    for (let i = 0; i < boundary; i++) {
      const a = (offset + i) * 3,
        b = (offset + ((i + 1) % boundary)) * 3
      const u = vertices.slice(a, a + 3),
        v = vertices.slice(b, b + 3)
      lines.push(...u, ...v)
      const s = [u[0], u[1], 0],
        t = [v[0], v[1], 0]
      walls.push(...u, ...v, ...t, ...u, ...t, ...s)
    }
  }
  return {
    id,
    vertices: new Float32Array(vertices),
    grove: new Float32Array(grove),
    indices: new Uint32Array(indices),
    lines: new Float32Array(lines),
    walls: new Float32Array(walls),
  }
}
async function load(data: string) {
  const [geo, png] = await Promise.all(
    ['json', 'png'].map(async (ext) => {
      const r = await fetch(data + 'geo.' + ext)
      if (!r.ok) throw new Error(r.statusText)
      return ext === 'json' ? r.json() : r.blob()
    }),
  )
  const c = new OffscreenCanvas(n, n).getContext('2d')!
  c.drawImage(await createImageBitmap(png), 0, 0)
  dem = c.getImageData(0, 0, n, n).data
  type Feature = { properties: { id: number }; geometry: { coordinates: Point[][][] } }
  const shapes: Shape[] = geo.features.map((f: Feature) => ({
    id: +f.properties.id,
    rings: f.geometry.coordinates.map((poly) => poly[0].map(project)),
  }))
  const meshes = shapes.map(build)
  const coast = distanceField(shapes)
  const buffers = meshes.flatMap((m) => [
    m.vertices.buffer,
    m.grove.buffer,
    m.lines.buffer,
    m.indices.buffer,
    m.walls.buffer,
  ])
  postMessage({ shapes, meshes, coast }, { transfer: [coast.buffer, ...buffers] })
}

self.onmessage = ({ data }) => load(data).catch(() => postMessage({ error: true }))

// Propagating vectors to shore keeps wave fronts round around small islands.
function distanceField(shapes: Shape[]) {
  const size = 1536,
    unknown = size + 1
  const ctx = new OffscreenCanvas(size, size).getContext('2d')!
  for (const { id, rings } of shapes)
    if (id !== 47)
      for (const ring of rings) {
        ctx.beginPath()
        for (const [x, y] of ring) ctx.lineTo(size * (0.5 + x / coastSpan), size * (0.5 + y / coastSpan))
        ctx.fill()
      }
  const { data } = ctx.getImageData(0, 0, size, size)
  const d = new Uint8Array(size * size).fill(255)
  const dx = new Int16Array(d.length),
    dy = new Int16Array(d.length)
  for (let i = 0; i < d.length; i++) if (data[i * 4 + 3] < 128) dx[i] = unknown
  for (const s of [1, -1]) {
    for (
      let i = s === 1 ? size + 1 : d.length - size - 2;
      i >= size + 1 && i < d.length - size - 1;
      i += s
    ) {
      let best = dx[i] ** 2 + dy[i] ** 2
      for (let j = 0; j < 4 && best > 1; j++) {
        const a = j === 0 ? s : (j - 2) * s,
          b = j === 0 ? 0 : s
        const k = i - a - b * size
        if (dx[k] === unknown) continue
        const x = dx[k] + a,
          y = dy[k] + b,
          r = x * x + y * y
        if (r < best) {
          dx[i] = x
          dy[i] = y
          best = r
        }
      }
      if (s === -1) d[i] = Math.min(255, Math.round(Math.sqrt(best) * 4))
    }
  }
  return d
}
