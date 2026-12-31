import climberUrl from '../../assets/things/climber.bin?url';
import portUrl from '../../assets/things/port.bin?url';
import spaceUrl from '../../assets/things/space.bin?url';
import stationUrl from '../../assets/things/station.bin?url';
import type { Vec3 } from '../linear/vec3.ts';
import { type LoadedPart, loadAsset, VERTEX } from './asset.ts';

const ASSETS = { climber: climberUrl, port: portUrl, station: stationUrl, space: spaceUrl };
export type Asset = keyof typeof ASSETS;

/** A part of an asset, and where it lies in the buffers that all parts share. */
export type Mesh = LoadedPart & {
  asset: Asset;
  /** The same with fewer triangles, for afar and for shadows. */
  twin?: Mesh;
  firstIndex: number;
  baseVertex: number;
  centre: Vec3;
  radius: number;
};
/** A stretch of instances of one part. */
export type Batch = { mesh: Mesh; first: number; count: number };

/** Everything that was modelled, on the GPU. */
export type Stock = { meshes: Mesh[]; vertices: GPUBuffer; indices: GPUBuffer };

export async function loadStock(device: GPUDevice): Promise<Stock> {
  const load = async (asset: Asset) =>
    (await loadAsset(ASSETS[asset])).map((part) => ({ ...part, asset }));
  const parts = (await Promise.all((Object.keys(ASSETS) as Asset[]).map(load))).flat();
  const buffer = (data: ArrayBuffer[], usage: number) =>
    device.createBuffer({
      size: data.reduce((sum, { byteLength }) => sum + byteLength, 0),
      usage: usage | GPUBufferUsage.COPY_DST,
    });
  const vertices = buffer(
    parts.map((p) => p.vertexData),
    GPUBufferUsage.VERTEX,
  );
  const indices = buffer(
    parts.map((p) => p.indexData.buffer),
    GPUBufferUsage.INDEX,
  );
  let [baseVertex, firstIndex] = [0, 0];
  const all = parts.map((part): Mesh => {
    device.queue.writeBuffer(vertices, baseVertex * VERTEX.arrayStride, part.vertexData);
    device.queue.writeBuffer(indices, firstIndex * 4, part.indexData);
    const centre = part.low.map((x, i) => x + (part.size[i] as number) / 2) as Vec3;
    const mesh = { ...part, baseVertex, firstIndex, centre, radius: Math.hypot(...part.size) / 2 };
    baseVertex += part.vertices;
    firstIndex += part.indices;
    return mesh;
  });
  const twinOf = (mesh: Mesh) =>
    all.find(({ asset, name }) => asset === mesh.asset && name === `${mesh.name}~`);
  const meshes = all.filter(({ name }) => !name.endsWith('~'));
  for (const mesh of meshes) mesh.twin = twinOf(mesh);
  return { meshes, vertices, indices };
}

export function drawBatches(pass: GPURenderPassEncoder, stock: Stock, batches: readonly Batch[]) {
  pass.setVertexBuffer(0, stock.vertices);
  pass.setIndexBuffer(stock.indices, 'uint32');
  for (const { mesh, first, count } of batches) {
    pass.drawIndexed(mesh.indices, count, mesh.firstIndex, mesh.baseVertex, first);
  }
}
