import { fleet } from './boats'
import polylabel from 'polylabel'
import * as T from 'three'
import { type Shape, type MeshData, tilt } from './geo'
import MeshWorker from './mesh.worker?worker'
import { piece, type Piece, shore } from './terrain'

export function createMap(select: (id: number) => void, ready: () => void, failed: () => void) {
  const el = document.querySelector<HTMLElement>('#world')!
  const renderer = new T.WebGLRenderer({ antialias: true, alpha: true })
  const canvas = renderer.domElement
  el.append(canvas)
  const scene = new T.Scene(),
    camera = new T.OrthographicCamera(-1, 1, 1, -1, 0.1, 150)
  camera.position.z = 60
  const light = new T.DirectionalLight(0xfff5df, 2.4)
  light.position.set(-5, 6, 8)
  scene.add(light, new T.HemisphereLight(0xfffaed, 0xbfe5ee, 1.6))
  const table = new T.Group(),
    map = new T.Group()
  table.rotation.x = -tilt
  table.add(map)
  scene.add(table)
  const inset = document.createElement('div')
  inset.className = 'inset'
  el.append(inset)
  const ocean = document.createElement('div')
  ocean.className = 'ocean'
  ocean.innerHTML = '<i></i><i></i>'
  el.append(ocean)
  const pieces = new Map<number, Piece>()
  const pin = document.createElement('div')
  pin.className = 'pin'
  el.append(pin)
  const centers = new Map<number, T.Vector3>()
  const paths = new Map<number, Path2D>()
  const ctx = document.createElement('canvas').getContext('2d')!
  let keyboard = 0,
    success = 0
  let data: Shape[] = [],
    w = 0,
    h = 0,
    top = 0,
    unit = 1,
    x0 = 0,
    y0 = 0,
    hover = 0,
    focus = 0,
    wrong = 0,
    reveal = 0
  let done = new Set<number>(),
    hints: number[] = []
  let zoom = 1,
    dx = 0,
    dy = 0,
    goal = 1,
    tx = 0,
    ty = 0,
    frame = 0
  let litAt = 0
  const signal = new T.Vector4()
  const reduce = matchMedia('(prefers-reduced-motion: reduce)')
  const boats = fleet(el, camera, reduce)
  let viewDirty = true
  function render() {
    frame = 0
    if (!data.length) return
    let anim = false
    function toward(a: number, b: number) {
      if (reduce.matches || Math.abs(a - b) < 0.0005) return b
      anim = true
      return a + (b - a) * 0.23
    }
    const moving = viewDirty || zoom !== goal || dx !== tx || dy !== ty
    viewDirty = false
    zoom = toward(zoom, goal)
    dx = toward(dx, tx)
    dy = toward(dy, ty)
    const width = Math.min(2.3, Math.max(0.92, unit * 0.021) * Math.sqrt(zoom))
    const elapsed = (performance.now() - litAt) / 1000
    for (const [id, p] of pieces) {
      const wave = p.paint.uniforms.wave.value
      if (id === success && !reduce.matches && elapsed < 0.86) {
        wave.z = elapsed * (id === 1 ? 6 : 3.75)
        anim = true
      } else wave.z = 0
      const up = id === focus || id === reveal || id === success
      p.edge.linewidth = width
      p.group.position.z = toward(p.group.position.z, up ? 0.19 : id === hover ? 0.095 : 0)
      const v = signal
      if (id === wrong) v.set(1, 0.32, 0.21, 0.92)
      else if (id === reveal || id === focus) v.set(1, 0.63, 0.19, 0.95)
      else if (id === success) v.set(0.04, 0.73, 0.56, 0.95)
      else if (id === hover) v.set(1, 0.86, 0.39, 0.84)
      else if (done.has(id)) v.set(0.04, 0.64, 0.69, 0.88)
      else if (hints.includes(id)) {
        v.set(0.44, 0.82, 1, 0.82)
        p.edge.linewidth = width * 1.4
      } else v.set(0, 0, 0, 0)
      const tint = p.paint.uniforms.highlight.value
      if (tint.w < 0.005) tint.copy(v).setW(0)
      if (v.w > 0) {
        tint.x = toward(tint.x, v.x)
        tint.y = toward(tint.y, v.y)
        tint.z = toward(tint.z, v.z)
      }
      tint.w = toward(tint.w, v.w)
    }
    if (moving) {
      camera.zoom = unit * zoom
      camera.position.x = x0 - dx / camera.zoom
      camera.position.y = y0 + dy / camera.zoom
      camera.updateProjectionMatrix()

      const left = w * (0.5 + 0.263 * zoom) + dx,
        upper = h * (0.5 + 0.29 * zoom) + dy
      inset.style.transform = `translate(${left}px,${upper}px) scale(${zoom})`
      ocean.style.transform = `translate(${dx}px,${dy}px) scale(${zoom})`
      const moved = zoom > 1.03 || Math.abs(dx) > 12 || Math.abs(dy) > 12
      el.classList.toggle('moved', moved)
      ocean.style.opacity = String(Math.max(0, 2 - zoom))
    }
    renderer.render(scene, camera)
    if (moving) boats.render()
    const id = reveal || success || keyboard
    pin.hidden = !id
    if (id && centers.has(id)) {
      const pt = centers.get(id)!.clone().project(camera)
      pin.style.left = ((pt.x + 1) * w) / 2 + 'px'
      pin.style.top = ((1 - pt.y) * h) / 2 + 'px'
      pin.classList.toggle('right', !!success)
    }
    if (anim) draw()
  }
  function draw() {
    if (!frame) frame = requestAnimationFrame(render)
  }
  function resize() {
    w = el.clientWidth
    h = el.clientHeight
    top = el.offsetTop
    renderer.setPixelRatio(Math.min(devicePixelRatio, 1.75))
    renderer.setSize(w, h)
    Object.assign(camera, { left: -w / 2, right: w / 2, top: h / 2, bottom: -h / 2 })
    if (!data.length) return
    const a = Math.min(0.57, Math.max(-0.13, Math.atan((w / h - 1) * 0.58)))
    map.rotation.z = -a
    const c = Math.cos(a),
      s = Math.sin(a),
      k = Math.cos(tilt)
    const box = new T.Box2()
    for (const r of data)
      if (r.id !== 47)
        for (const ring of r.rings)
          for (const [x, y] of ring) box.expandByPoint(new T.Vector2(x * c + y * s, (y * c - x * s) * k))
    const size = box.getSize(new T.Vector2()),
      center = box.getCenter(new T.Vector2())
    const margin = w > 640 && h < 800 ? Math.max(0, 85 - h * 0.07) : 0
    unit = Math.min((w * 0.91) / size.x, (h * 0.86 - margin) / size.y)
    x0 = center.x
    y0 = center.y + 0.05 + (margin * 0.5) / unit
    viewDirty = true
    boats.resize(w, h, unit, x0, y0)
    const ok = pieces.get(47)!.group
    const ox = x0 + (w * 0.263) / unit,
      oy = (y0 - (h * 0.29) / unit) / k
    ok.position.x = ox * c - oy * s + 7.35 * 1.25
    ok.position.y = ox * s + oy * c + 10.48 * 1.25
    ok.scale.set(1.25, 1.25, 1)
    document.documentElement.style.setProperty('--north', a + 'rad')
    inset.style.width = unit * 2.36 + 'px'
    // Project the resting borders once, so lifting a hovered piece cannot move its hit area.
    for (const [id, p] of pieces) {
      const path = new Path2D(),
        pos = p.group.position
      const lines = p.lines
      const main: [number, number][] = []
      let prevX,
        prevY,
        first = true
      for (let i = 0; i < lines.length; i += 6) {
        const x = lines[i] * p.group.scale.x + pos.x,
          y = lines[i + 1] * p.group.scale.y + pos.y
        const u = (x * c + y * s) * unit,
          v = ((y * c - x * s) * k + lines[i + 2] * Math.sin(tilt)) * unit
        if (lines[i] !== prevX || lines[i + 1] !== prevY) {
          path.moveTo(u, v)
          first = i === 0
        } else path.lineTo(u, v)
        if (first) main.push([u, v])
        prevX = lines[i + 3]
        prevY = lines[i + 4]
      }
      paths.set(id, path)
      const [x, y] = polylabel([main], 0.35)
      centers.set(id, new T.Vector3(x / unit, y / unit, 0))
    }
    draw()
  }
  canvas.addEventListener('webglcontextrestored', draw)
  const worker = new MeshWorker()
  worker.onerror = failed
  worker.onmessage = ({
    data: result,
  }: {
    data: { shapes: Shape[]; meshes: MeshData[]; coast: Uint8Array<ArrayBuffer> }
  }) => {
    if (!result.shapes) {
      worker.terminate()
      failed()
      return
    }
    data = result.shapes
    for (const m of result.meshes) {
      const p = piece(m)
      const shape = data.find((s) => s.id === m.id)!
      const [x, y] = polylabel([shape.rings[0]], 0.02)
      p.paint.uniforms.wave.value.set(x, y, 0)
      pieces.set(m.id, p)
      map.add(p.group)
    }
    map.add(shore(result.coast))
    worker.terminate()
    resize()
    el.classList.add('ready')
    ready()
  }
  worker.postMessage(new URL('.', document.baseURI).href)
  new ResizeObserver(() => {
    if (el.clientWidth !== w || el.clientHeight !== h) resize()
  }).observe(el)
  function hit(x: number, y: number) {
    const u = (x - w / 2 - dx) / zoom + x0 * unit,
      v = (h / 2 - y + top + dy) / zoom + y0 * unit
    for (const [id, path] of paths) if (ctx.isPointInPath(path, u, v)) return id
    return Math.hypot(u - x0 * unit - w * 0.263, v - y0 * unit + h * 0.29) < 1.18 * unit ? 47 : 0
  }
  canvas.tabIndex = 0
  canvas.onkeydown = (e) => {
    if (!data.length) return
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault()
      if (keyboard) select(keyboard)
    } else if (e.key.startsWith('Arrow')) {
      e.preventDefault()
      goal = 1
      tx = ty = 0
      const step = e.key === 'ArrowDown' || e.key === 'ArrowRight' ? 1 : -1
      keyboard = keyboard ? ((keyboard - 1 + step + 47) % 47) + 1 : step > 0 ? 1 : 47
      change(keyboard)
    }
  }
  canvas.onblur = () => {
    keyboard = 0
    change(0)
    draw()
  }
  function change(id: number) {
    if (hover !== id) {
      hover = id
      canvas.style.cursor = id ? 'pointer' : 'grab'
      draw()
    }
  }
  function clamp() {
    tx = Math.min(w * goal * 0.5, Math.max(-w * goal * 0.5, tx))
    ty = Math.min(h * goal * 0.5, Math.max(-h * goal * 0.5, ty))
  }
  function scale(f: number, x = w / 2, y = h / 2) {
    change(0)
    const prev = goal
    goal = Math.max(1, Math.min(9, goal * f))
    tx = (x - w / 2) * (1 - goal / prev) + (tx * goal) / prev
    ty = (y - h / 2) * (1 - goal / prev) + (ty * goal) / prev
    if (goal === 1) tx = ty = 0
    clamp()
    draw()
  }
  const points = new Map<number, T.Vector2>()
  let drag = false,
    start = new T.Vector2()
  canvas.onpointerdown = (e) => {
    keyboard = 0
    draw()
    canvas.setPointerCapture(e.pointerId)
    start = new T.Vector2(e.clientX, e.clientY)
    points.set(e.pointerId, start.clone())
    drag = points.size > 1
  }
  canvas.onpointermove = (e) => {
    const p = points.get(e.pointerId),
      q = new T.Vector2(e.clientX, e.clientY)
    if (!p) {
      if (keyboard) {
        keyboard = 0
        draw()
      }
      if (e.pointerType === 'mouse') change(hit(q.x, q.y))
      return
    }
    if (start.distanceTo(q) > 5) drag = true
    if (!drag) return
    change(0)
    const other = Array.from(points.values()).find((o) => o !== p)
    if (other) scale(q.distanceTo(other) / Math.max(1, p.distanceTo(other)), other.x, other.y - top)
    else {
      tx += q.x - p.x
      ty += q.y - p.y
      clamp()
      draw()
    }
    p.copy(q)
  }
  canvas.onpointerleave = () => change(0)
  canvas.onpointercancel = (e) => points.delete(e.pointerId)
  canvas.onpointerup = (e) => {
    points.delete(e.pointerId)
    if (!drag) {
      const id = hit(e.clientX, e.clientY)
      if (id) select(id)
    }
  }
  canvas.addEventListener(
    'wheel',
    (e) => {
      e.preventDefault()
      scale(Math.exp(-e.deltaY * (e.deltaMode ? 0.05 : 0.002)), e.clientX, e.clientY - top)
    },
    { passive: false },
  )
  // Reuse the same GL context for a small isolated model, cached for the question.
  let previewId = 0,
    preview = ''
  function shape(id: number) {
    if (previewId !== id) {
      const p = pieces.get(id)!
      const model = new T.Group()
      const [land, walls, outline] = p.group.children
      model.add(land.clone(), walls.clone())
      model.rotation.x = -0.48
      const stage = new T.Scene()
      stage.add(light.clone(), new T.AmbientLight(0xffffff, 1.3), model)
      const box = new T.Box3().setFromObject(model, true)
      model.add(outline.clone())
      const center = box.getCenter(new T.Vector3()),
        size = box.getSize(new T.Vector3())
      const r = Math.max(size.x / 1.5, size.y) * 0.52
      const cam = new T.OrthographicCamera(-r * 1.5, r * 1.5, r, -r, 0.01, 100)
      cam.position.set(center.x, center.y, 30)
      const thumb = document.createElement('canvas')
      thumb.width = 300
      thumb.height = 200
      const dpr = renderer.getPixelRatio()
      const color = p.paint.uniforms.highlight.value
      const old = color.clone()
      color.set(0, 0, 0, 0)
      const oldWidth = p.edge.linewidth
      p.edge.linewidth = 1.2 / dpr
      renderer.setViewport(0, 0, 300 / dpr, 200 / dpr)
      renderer.render(stage, cam)
      thumb.getContext('2d')!.drawImage(canvas, 0, canvas.height - 200, 300, 200, 0, 0, 300, 200)
      renderer.setViewport(0, 0, w, h)
      p.edge.linewidth = oldWidth
      color.copy(old)
      preview = thumb.toDataURL()
      previewId = id
      draw()
    }
    return `<img class="shape" src="${preview}" alt="">`
  }
  return {
    scale,
    shape,
    reset() {
      change(0)
      goal = 1
      tx = ty = 0
      draw()
    },
    update(state: {
      done: Set<number>
      hints: number[]
      wrong: number
      reveal: number
      focus: number
      success: number
    }) {
      if (state.success && state.success !== success) litAt = performance.now()
      ;({ done, hints, wrong, reveal, focus, success } = state)
      draw()
    },
  }
}
