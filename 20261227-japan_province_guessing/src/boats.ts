import * as T from 'three'
import { tilt } from './geo'

type XYZ = [number, number, number]

// The hull runs along X, bow forward. Loft the planks and spars into a single
// vertex-coloured mesh so the rigging adds no draw calls.
function vessel() {
  const points: number[] = [],
    colours: number[] = []
  function triangle(colour: number, a: XYZ, b: XYZ, c: XYZ) {
    points.push(...a, ...b, ...c)
    const rgb = new T.Color(colour).toArray()
    colours.push(...rgb, ...rgb, ...rgb)
  }
  function quad(colour: number, a: XYZ, b: XYZ, c: XYZ, d: XYZ) {
    triangle(colour, a, b, c)
    triangle(colour, a, c, d)
  }
  function beam(a: XYZ, b: XYZ, r: number, colour = 0x281e29) {
    const along = new T.Vector3(...b).sub(new T.Vector3(...a)).normalize()
    const u = new T.Vector3(0, 1, 0).cross(along).normalize().multiplyScalar(r)
    const v = new T.Vector3().crossVectors(along, u)
    const offset = (p: XYZ, n: T.Vector3): XYZ => [p[0] + n.x, p[1] + n.y, p[2] + n.z]
    const edges = [u, v, u.clone().negate(), v.clone().negate()]
    edges.forEach((d, i) => {
      const e = edges[(i + 1) % 4]
      quad(colour, offset(a, d), offset(b, d), offset(b, e), offset(a, e))
    })
  }

  const stations = [
    [-0.62, 0.105, 0.23],
    [-0.44, 0.16, 0.16],
    [-0.14, 0.176, 0.145],
    [0.24, 0.164, 0.16],
    [0.47, 0.113, 0.2],
    [0.72, 0.004, 0.33],
  ]
  const plank = [0x241b29, 0x833626, 0x38222b, 0xc78644, 0x201c29]
  function rail(i: number, side: number, t: number): XYZ {
    const [x, width, z] = stations[i]
    return [x * (0.85 + 0.15 * t), side * width * (0.65 + 0.35 * t), z * 1.25 * t]
  }
  for (let i = 1; i < stations.length; i++) {
    const bands = [0, 0.31, 0.45, 0.77, 0.89, 1]
    for (const side of [-1, 1])
      plank.forEach((color, j) => {
        const a = bands[j],
          b = bands[j + 1]
        quad(color, rail(i - 1, side, a), rail(i, side, a), rail(i, side, b), rail(i - 1, side, b))
      })
    quad(0xaa6036, rail(i - 1, -1, 1), rail(i, -1, 1), rail(i, 1, 1), rail(i - 1, 1, 1))
  }
  quad(0x45282a, rail(0, -1, 0), rail(0, 1, 0), rail(0, 1, 1), rail(0, -1, 1))
  // Cabin, amber paper windows, overhanging roof and steering oar.
  for (const side of [-1, 1]) {
    const y = side * 0.115
    quad(0x5c3325, [-0.48, y, 0.15], [-0.17, y, 0.15], [-0.17, y, 0.32], [-0.48, y, 0.32])
    for (let i = 0; i < 3; i++) {
      const x = -0.46 + i * 0.098
      quad(
        0xffc562,
        [x, y * 1.01, 0.205],
        [x + 0.066, y * 1.01, 0.205],
        [x + 0.066, y * 1.01, 0.286],
        [x, y * 1.01, 0.286],
      )
    }
    quad(0x342438, [-0.51, y * 1.3, 0.31], [-0.14, y * 1.3, 0.31], [-0.14, 0, 0.39], [-0.51, 0, 0.39])
  }
  for (const x of [-0.48, -0.17])
    quad(0x602d26, [x, -0.115, 0.16], [x, 0.115, 0.16], [x, 0.115, 0.33], [x, -0.115, 0.33])
  beam([-0.5, 0, 0.19], [-0.84, 0.13, 0.013], 0.028, 0x422632)
  beam([0.06, 0, 0.14], [0.03, 0, 1.67], 0.022)
  for (const side of [-1, 1]) {
    beam([side * 0.56, 0, 0.24], [0.03, 0, 1.59], 0.005)
    beam([0, side * 0.16, 0.17], [0.03, 0, 1.51], 0.005)
  }
  beam([-0.16, -0.073, 1.484], [0.54, 0.04, 1.556], 0.016)
  quad(0xdc3b24, [0.03, 0, 1.67], [-0.32, 0.05, 1.63], [-0.22, 0.01, 1.56], [0.03, 0, 1.58])

  const geometry = new T.BufferGeometry()
  geometry.setAttribute('position', new T.Float32BufferAttribute(points, 3))
  geometry.setAttribute('color', new T.Float32BufferAttribute(colours, 3))
  geometry.computeVertexNormals()
  const hull = new T.Mesh(
    geometry,
    new T.MeshLambertMaterial({ vertexColors: true, side: T.DoubleSide }),
  )
  return new T.Group().add(hull, sail())
}

// Print the seams and sun on the cloth so all marks follow its camber.
function sail() {
  const linen = document.createElement('canvas')
  linen.width = linen.height = 256
  const ctx = linen.getContext('2d')!
  ctx.fillStyle = '#ffe7b7'
  ctx.fillRect(0, 0, 256, 256)
  ctx.fillStyle = '#ab7142'
  for (let i = 0; i < 8; i++) ctx.fillRect(i * 32, 0, 2, 256)
  for (let j = 0; j < 6; j++) ctx.fillRect(0, (j * 256) / 6, 256, 2)
  ctx.fillStyle = '#bd3524'
  ctx.beginPath()
  ctx.arc(128, 117, 48, 0, Math.PI * 2)
  ctx.fill()
  const map = new T.CanvasTexture(linen)
  map.colorSpace = T.SRGBColorSpace
  const cloth = new T.PlaneGeometry(1, 1, 16, 12)
  const { position, uv } = cloth.attributes
  for (let i = 0; i < position.count; i++) {
    const u = uv.getX(i) * 2 - 1,
      v = uv.getY(i)
    const bend = (1 - u * u) * 0.09 * (1 - v) + Math.sin(v * Math.PI) * 0.13
    position.setXYZ(
      i,
      0.19 + u * (0.365 - 0.025 * v) + bend * 0.32,
      -0.015 + u * 0.055 - bend,
      0.44 + v * 1.08 + u * 0.036,
    )
  }
  cloth.computeVertexNormals()
  return new T.Mesh(cloth, new T.MeshLambertMaterial({ map, side: T.DoubleSide }))
}

function wake() {
  const canvas = document.createElement('canvas')
  canvas.width = 512
  canvas.height = 192
  const ctx = canvas.getContext('2d')!
  ctx.scale(128, 128)
  ctx.translate(2.95, 0.75)
  ctx.fillStyle = '#07152d9c'
  ctx.beginPath()
  ctx.ellipse(-0.03, 0.045, 0.67, 0.2, 0, 0, Math.PI * 2)
  ctx.fill()
  for (const side of [-1, 1]) {
    ctx.strokeStyle = '#d2e7d3'
    for (let i = 0; i < 12; i++) {
      ctx.globalAlpha = 0.78 - i * 0.06
      ctx.lineWidth = 0.009 + (i % 3) * 0.004
      const x = 0.6 - i * 0.153,
        y = side * (0.065 + 0.043 * i)
      ctx.beginPath()
      ctx.moveTo(x, y)
      ctx.quadraticCurveTo(x - 0.28, y + 0.16 * side, x - 0.53, y + 0.145 * side)
      ctx.stroke()
    }
  }
  ctx.globalAlpha = 0.35
  ctx.fillStyle = '#daead7'
  for (let i = 1; i < 23; i++) {
    ctx.fillRect(0.64 - i * 0.1, (i % 2 ? 1 : -1) * (0.09 + i * 0.016), 0.06 + (i % 4) * 0.035, 0.012)
  }
  const tex = new T.CanvasTexture(canvas)
  tex.colorSpace = T.SRGBColorSpace
  const mesh = new T.Mesh(
    new T.PlaneGeometry(4, 1.5),
    new T.MeshBasicMaterial({ map: tex, transparent: true }),
  )
  mesh.position.x = -0.95
  return mesh
}

// Share the terrain camera, but only clear and redraw the small fleet during idle animation.
export function fleet(el: HTMLElement, camera: T.OrthographicCamera, reduce: MediaQueryList) {
  const renderer = new T.WebGLRenderer({ alpha: true, antialias: true })
  renderer.domElement.className = 'boats'
  el.append(renderer.domElement)
  const scene = new T.Scene(),
    sea = new T.Group()
  const light = new T.DirectionalLight(0xffedbb, 2.1)
  light.position.set(-4, 4, 8)
  scene.add(sea, light, new T.AmbientLight(0xfff7ea, 2))
  sea.rotation.x = -tilt
  const ship = vessel(),
    foam = wake()
  const boats = [ship, ship.clone()].map((model) => {
    const group = new T.Group()
    group.add(model, foam.clone())
    sea.add(group)
    return { group, model }
  })
  const k = Math.cos(tilt)
  let last = 0,
    visible = false
  function render() {
    const inFrame = boats.some(({ group }) => {
      const p = group.userData
      const extent = 3.1 * group.scale.x + 0.56
      return (
        Math.abs(p.x - camera.position.x) < camera.right / camera.zoom + extent &&
        Math.abs(p.y * k - camera.position.y) < camera.top / camera.zoom + extent
      )
    })
    if (!inFrame && !visible) return
    if (visible !== inFrame) {
      visible = inFrame
      motion()
    }
    const t = reduce.matches ? 0 : performance.now() / 1000
    for (const [i, { group, model }] of boats.entries()) {
      const phase = t * 0.052 + i * 2
      group.position.x = group.userData.x + Math.sin(phase) * 0.56
      group.position.y = group.userData.y + Math.cos(phase) * 0.17
      group.rotation.z = (i ? -0.33 : 0.18) + 0.075 * Math.sin(phase)
      model.rotation.x = 0.063 * Math.sin(t * 1.8 + i)
      model.rotation.y = 0.035 * Math.cos(t * 1.3 + i)
      model.position.z = 0.011 * Math.sin(t * 2 + i)
    }
    renderer.render(scene, camera)
    last = performance.now()
  }
  function animate(now: number) {
    if (visible && now - last >= 40) render()
  }
  function motion() {
    renderer.setAnimationLoop(visible && !reduce.matches ? animate : null)
  }
  reduce.addEventListener('change', motion)
  renderer.domElement.addEventListener('webglcontextrestored', render)
  return {
    render,
    resize(w: number, h: number, unit: number, x: number, y: number) {
      renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5))
      renderer.setSize(w, h)
      const small = w <= 640
      const positions = [
        [small ? 0.335 : 0.32, small ? -0.12 : w / h > 1.85 ? -0.09 : -0.045],
        [small ? -0.265 : -0.094, small ? 0.245 : 0.23],
      ]
      boats.forEach(({ group }, i) => {
        group.userData.x = x + (w * positions[i][0]) / unit
        group.userData.y = (y + (h * positions[i][1]) / unit) / k
        group.scale.setScalar(i ? 0.56 : 0.83)
      })
    },
  }
}
