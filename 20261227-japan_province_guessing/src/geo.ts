export type Point = [number, number]
export type Shape = { id: number; rings: Point[][] }
export const project = ([lon, lat]: Point): Point => [(lon - 137) * 0.8, lat - 37]
export const tilt = 0.56
export type MeshData = {
  id: number
  vertices: Float32Array
  grove: Float32Array
  indices: Uint32Array
  lines: Float32Array
  walls: Float32Array
}
export const coastSpan = 21
