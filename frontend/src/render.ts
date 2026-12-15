import { applyXf, bboxOfObjects, BBox, Xf } from './geometry'
import { SimStream } from './sim'
import { EmbObject, Design, MagicState, Pt, StitchData } from './types'
import { Show, ViewState } from './store'

const imgCache = new Map<string, HTMLImageElement>()
export function getImage(url: string, onLoad: () => void): HTMLImageElement | null {
  let im = imgCache.get(url)
  if (!im) {
    im = new Image()
    im.onload = onLoad
    im.src = url
    imgCache.set(url, im)
  }
  return im.complete && im.naturalWidth ? im : null
}

export interface Viewport { x: number; y: number; w: number; h: number }
export interface Draft { kind: 'rect' | 'ellipse' | 'poly' | 'path' | 'line'; pts: Pt[]; cursor?: Pt | null; closed?: boolean; manual?: boolean }
export interface RenderState {
  w: number; h: number; dpr: number
  view: ViewState; design: Design; stitches: Record<string, StitchData>
  selection: string[]; show: Show; compare: 'off' | 'wipe' | 'side'; wipe: number
  stream: SimStream | null; simOn: boolean; simPos: number
  soloId: string | null
  transient: { ids: string[]; xf: Xf } | null
  draft: Draft | null
  marquee: [Pt, Pt] | null
  selBox: BBox | null
  hover: string | null
  rotation?: number
  editId?: string | null
  tool?: string
  measure?: [Pt, Pt] | null
  magic?: MagicState | null
}

const ANGLED = new Set(['tatami', 'fishbone', 'zigzag'])
/** Stitch-angle handle of an object (reshape tool), or null when the angle is not used (turning satin, runs...). */
export function angleHandle(o: EmbObject, zoom: number): { center: Pt; handle: Pt } | null {
  const uses = o.closed && (ANGLED.has(o.stitchType) || (o.stitchType === 'satin' && o.followShape === false))
  if (!uses) return null
  const b = bboxOfObjects([o])
  const R = Math.max(Math.min(Math.min(b.w, b.h) * 0.45, 25), 26 / zoom)
  const a = (o.angle * Math.PI) / 180
  return { center: [b.cx, b.cy], handle: [b.cx + Math.cos(a) * R, b.cy - Math.sin(a) * R] }
}

export const HANDLE = 7
export const ROT_OFFSET = 26
export const RULER = 18

export function worldToScreen(view: ViewState, vp: Viewport, p: Pt): Pt {
  return [vp.x + vp.w / 2 + (p[0] - view.cx) * view.zoom, vp.y + vp.h / 2 + (p[1] - view.cy) * view.zoom]
}
export function screenToWorld(view: ViewState, vp: Viewport, p: Pt): Pt {
  return [view.cx + (p[0] - vp.x - vp.w / 2) / view.zoom, view.cy + (p[1] - vp.y - vp.h / 2) / view.zoom]
}
/** The viewport where the editable generated design lives. */
export function mainViewport(s: { w: number; h: number; compare: string }): Viewport {
  if (s.compare === 'side') return { x: s.w / 2, y: 0, w: s.w / 2, h: s.h }
  return { x: 0, y: 0, w: s.w, h: s.h }
}

function pathOf(ctx: CanvasRenderingContext2D, pts: Pt[], close: boolean) {
  pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])))
  if (close) ctx.closePath()
}

function drawObjectShape(ctx: CanvasRenderingContext2D, o: EmbObject) {
  ctx.beginPath()
  pathOf(ctx, o.points, o.closed)
  if (o.closed) o.holes.forEach(h => pathOf(ctx, h, true))
}

// ---------------------------------------------------------------- realistic ("TrueView"-like) thread rendering
const toneCache = new Map<string, { dark: string; light: string }>()
function tones(hex: string) {
  let t = toneCache.get(hex)
  if (!t) {
    const h = hex.replace('#', '')
    const r = parseInt(h.slice(0, 2), 16), g = parseInt(h.slice(2, 4), 16), b = parseInt(h.slice(4, 6), 16)
    const f = (v: number) => Math.round(v).toString(16).padStart(2, '0')
    t = { dark: '#' + f(r * 0.55) + f(g * 0.55) + f(b * 0.55), light: '#' + f(r + (255 - r) * 0.6) + f(g + (255 - g) * 0.6) + f(b + (255 - b) * 0.6) }
    toneCache.set(hex, t)
  }
  return t
}
/** Every stitch becomes its own short capsule, slightly shortened so needle penetrations show. */
function stitchPath(pts: ArrayLike<number>[] | null, xs?: Float32Array, ys?: Float32Array, jump?: Uint8Array, from = 0, to = -1): Path2D {
  const path = new Path2D()
  const n = pts ? pts.length : to + 1
  const X = (i: number) => (pts ? (pts[i] as any)[0] : xs![i]), Y = (i: number) => (pts ? (pts[i] as any)[1] : ys![i])
  const J = (i: number) => (pts ? (pts[i] as any)[2] === 1 : jump![i] === 1)
  for (let i = Math.max(from, 1); i < n; i++) {
    if (J(i)) continue
    const ax = X(i - 1), ay = Y(i - 1), bx = X(i), by = Y(i)
    const dx = bx - ax, dy = by - ay, L = Math.hypot(dx, dy)
    if (L < 1e-4) continue
    const inset = L > 0.5 ? 0.09 : L * 0.12
    const ux = (dx / L) * inset, uy = (dy / L) * inset
    path.moveTo(ax + ux, ay + uy); path.lineTo(bx - ux, by - uy)
  }
  return path
}
const THREAD_MM = 0.4
function threadStroke(ctx: CanvasRenderingContext2D, path: Path2D, color: string, zoom: number, alpha = 1) {
  const lw = Math.max(THREAD_MM, 0.9 / zoom)
  const t = tones(color)
  ctx.globalAlpha = alpha
  ctx.lineCap = 'round'; ctx.lineJoin = 'round'
  ctx.save(); ctx.translate(lw * 0.14, lw * 0.22)
  ctx.strokeStyle = 'rgba(0,0,0,0.33)'; ctx.lineWidth = lw * 1.12; ctx.stroke(path)
  ctx.restore()
  ctx.strokeStyle = t.dark; ctx.lineWidth = lw; ctx.stroke(path)
  ctx.strokeStyle = color; ctx.lineWidth = lw * 0.7; ctx.stroke(path)
  if (lw * zoom >= 2.2) { // highlight only when the thread is big enough on screen to show it
    ctx.save(); ctx.translate(-lw * 0.1, -lw * 0.14)
    ctx.strokeStyle = t.light; ctx.lineWidth = lw * 0.24; ctx.globalAlpha = alpha * 0.9; ctx.stroke(path)
    ctx.restore()
  }
  ctx.globalAlpha = 1
}

function strokeStitches(ctx: CanvasRenderingContext2D, pts: [number, number, number][], color: string, lw: number, jumps: boolean, alpha = 1, realistic = false, zoom = 1) {
  if (!pts.length) return
  if (realistic && THREAD_MM * zoom >= 1.2) {
    threadStroke(ctx, stitchPath(pts), color, zoom, alpha)
  } else {
    ctx.globalAlpha = alpha
    ctx.lineCap = 'round'; ctx.lineJoin = 'round'
    ctx.beginPath()
    let pen = false
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i]
      if (p[2] === 1 || i === 0) { ctx.moveTo(p[0], p[1]); pen = true; continue }
      if (pen) ctx.lineTo(p[0], p[1])
    }
    ctx.strokeStyle = 'rgba(0,0,0,0.30)'; ctx.lineWidth = lw * 1.35
    ctx.save(); ctx.translate(lw * 0.18, lw * 0.18); ctx.stroke(); ctx.restore()
    ctx.strokeStyle = color; ctx.lineWidth = lw
    ctx.stroke()
  }
  if (jumps) {
    ctx.globalAlpha = alpha
    ctx.beginPath()
    for (let i = 1; i < pts.length; i++) if (pts[i][2] === 1) { ctx.moveTo(pts[i - 1][0], pts[i - 1][1]); ctx.lineTo(pts[i][0], pts[i][1]) }
    ctx.strokeStyle = '#e5484d'; ctx.lineWidth = Math.max(lw * 0.35, 0.05); ctx.setLineDash([lw * 3, lw * 3]); ctx.stroke(); ctx.setLineDash([])
  }
  ctx.globalAlpha = 1
}

function drawGenerated(ctx: CanvasRenderingContext2D, s: RenderState) {
  const { design, stitches, show, soloId } = s
  const z = s.view.zoom
  const lw = Math.max(0.6 / z, Math.min(0.38, 3 / z))
  const objs = [...design.objects].sort((a, b) => a.sequence - b.sequence)
  const sim = s.simOn && s.stream
  for (const o of objs) {
    if (!o.visible || (soloId && soloId !== o.id)) continue
    const trans = s.transient && s.transient.ids.includes(o.id) ? s.transient.xf : null
    ctx.save()
    if (trans) {
      ctx.translate(trans.ox + trans.dx, trans.oy + trans.dy); ctx.rotate((trans.rot * Math.PI) / 180); ctx.scale(trans.sx, trans.sy); ctx.translate(-trans.ox, -trans.oy)
    }
    if (show.vectors || (!show.stitches && !sim)) {
      drawObjectShape(ctx, o)
      ctx.globalAlpha = show.stitches ? 0.28 : 0.95
      ctx.fillStyle = o.color
      if (o.closed) ctx.fill('evenodd')
      else { ctx.strokeStyle = o.color; ctx.lineWidth = o.strokeWidth; ctx.lineCap = 'round'; ctx.stroke() }
      ctx.globalAlpha = 1
    }
    if (show.stitches && !sim) {
      const st = stitches[o.id]
      if (st) {
        const lwObj = lw
        if (!show.realistic) strokeStitches(ctx, st.underlay, o.color, lwObj * 0.8, show.jumps, 0.35)
        strokeStitches(ctx, st.top, o.color, lwObj, show.jumps, 1, show.realistic, s.view.zoom)
      }
    }
    ctx.restore()
  }
  if (sim && s.stream) drawSim(ctx, s, lw)
}

function drawSim(ctx: CanvasRenderingContext2D, s: RenderState, lw: number) {
  const st = s.stream!
  const end = Math.min(Math.floor(s.simPos), st.n - 1)
  ctx.lineCap = 'round'; ctx.lineJoin = 'round'
  let i = 0
  while (i <= end) {
    // run of same colour & same object without jumps
    const ci = st.colorIdx[i]
    ctx.beginPath()
    ctx.moveTo(st.x[i], st.y[i])
    let j = i + 1
    const jumpSegs: [number, number, number, number][] = []
    while (j <= end && st.colorIdx[j] === ci) {
      if (st.jump[j]) { if (s.show.jumps) jumpSegs.push([st.x[j - 1], st.y[j - 1], st.x[j], st.y[j]]); ctx.moveTo(st.x[j], st.y[j]) } else ctx.lineTo(st.x[j], st.y[j])
      j++
    }
    if (s.show.realistic && THREAD_MM * s.view.zoom >= 1.2) {
      threadStroke(ctx, stitchPath(null, st.x, st.y, st.jump, i + 1, j - 1), st.colors[ci], s.view.zoom)
    } else {
      ctx.strokeStyle = 'rgba(0,0,0,0.28)'; ctx.lineWidth = lw * 1.35
      ctx.save(); ctx.translate(lw * 0.18, lw * 0.18); ctx.stroke(); ctx.restore()
      ctx.strokeStyle = st.colors[ci]; ctx.lineWidth = lw
      ctx.stroke()
    }
    if (jumpSegs.length) {
      ctx.beginPath(); jumpSegs.forEach(([a, b, c, d]) => { ctx.moveTo(a, b); ctx.lineTo(c, d) })
      ctx.strokeStyle = '#e5484d'; ctx.lineWidth = Math.max(lw * 0.35, 0.05); ctx.setLineDash([lw * 3, lw * 3]); ctx.stroke(); ctx.setLineDash([])
    }
    i = j
  }
  // colour-change markers
  st.colorChanges.forEach((idx, k) => {
    if (idx > end) return
    const z2 = s.view.zoom
    ctx.beginPath(); ctx.arc(st.x[idx], st.y[idx], 8 / z2, 0, Math.PI * 2)
    ctx.fillStyle = '#fff'; ctx.fill(); ctx.strokeStyle = st.colors[st.colorIdx[idx]]; ctx.lineWidth = 2 / z2; ctx.stroke()
    ctx.fillStyle = '#111'; ctx.font = `${10 / z2}px sans-serif`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(String(k + 2), st.x[idx], st.y[idx])
  })
  // needle
  if (end >= 0) {
    const z = s.view.zoom
    ctx.beginPath(); ctx.arc(st.x[end], st.y[end], 5 / z, 0, Math.PI * 2)
    ctx.fillStyle = '#ff3b30'; ctx.fill(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5 / z; ctx.stroke()
  }
}

function drawGrid(ctx: CanvasRenderingContext2D, s: RenderState, vp: Viewport) {
  const z = s.view.zoom
  const tl = screenToWorld(s.view, vp, [vp.x, vp.y]), br = screenToWorld(s.view, vp, [vp.x + vp.w, vp.y + vp.h])
  const steps = [1, 5, 10, 50]
  steps.forEach(st => {
    const px = st * z
    if (px < 7) return
    ctx.beginPath()
    for (let x = Math.floor(tl[0] / st) * st; x <= br[0]; x += st) { ctx.moveTo(x, tl[1]); ctx.lineTo(x, br[1]) }
    for (let y = Math.floor(tl[1] / st) * st; y <= br[1]; y += st) { ctx.moveTo(tl[0], y); ctx.lineTo(br[0], y) }
    ctx.strokeStyle = st >= 50 ? 'rgba(60,70,90,0.22)' : st >= 10 ? 'rgba(60,70,90,0.12)' : 'rgba(60,70,90,0.06)'
    ctx.lineWidth = 1 / z
    ctx.stroke()
  })
}

function drawHoop(ctx: CanvasRenderingContext2D, s: RenderState) {
  const m = s.design.machine, z = s.view.zoom
  ctx.fillStyle = '#fdfdfb'
  ctx.fillRect(-m.hoopWidth / 2, -m.hoopHeight / 2, m.hoopWidth, m.hoopHeight)
}
function drawHoopFrame(ctx: CanvasRenderingContext2D, s: RenderState) {
  const m = s.design.machine, z = s.view.zoom
  ctx.strokeStyle = '#6b7280'; ctx.lineWidth = 1.6 / z
  ctx.strokeRect(-m.hoopWidth / 2, -m.hoopHeight / 2, m.hoopWidth, m.hoopHeight)
  ctx.setLineDash([5 / z, 4 / z]); ctx.strokeStyle = '#3b82f6'; ctx.lineWidth = 1 / z
  ctx.strokeRect(-m.maxWidth / 2, -m.maxHeight / 2, m.maxWidth, m.maxHeight)
  ctx.setLineDash([])
  ctx.strokeStyle = 'rgba(59,130,246,0.7)'; ctx.beginPath()
  ctx.moveTo(-4, 0); ctx.lineTo(4, 0); ctx.moveTo(0, -4); ctx.lineTo(0, 4); ctx.lineWidth = 1 / z; ctx.stroke()
  ctx.fillStyle = '#6b7280'; ctx.font = `${11 / z}px sans-serif`; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom'
  ctx.fillText(`Hoop ${m.hoopWidth}×${m.hoopHeight} mm`, -m.hoopWidth / 2 + 2 / z, -m.hoopHeight / 2 - 3 / z)
  ctx.fillStyle = '#3b82f6'; ctx.textAlign = 'right'
  ctx.fillText(`Max design ${m.maxWidth}×${m.maxHeight} mm`, m.hoopWidth / 2, -m.hoopHeight / 2 - 3 / z)
}

function drawReference(ctx: CanvasRenderingContext2D, s: RenderState, alpha: number, redraw: () => void) {
  const r = s.design.reference
  if (!r) return
  const im = getImage(r.dataUrl, redraw)
  if (!im) return
  ctx.globalAlpha = alpha
  ctx.drawImage(im, -r.widthMm / 2, -r.heightMm / 2, r.widthMm, r.heightMm)
  ctx.globalAlpha = 1
}

const CAT_COLORS: Record<string, string> = { flower: '#e11d74', petal: '#c026d3', leaf: '#16a34a', stem: '#15803d', 'flower-center': '#d97706', dot: '#ea580c', border: '#2563eb', outline: '#2563eb', shape: '#475569' }
function drawDetection(ctx: CanvasRenderingContext2D, s: RenderState) {
  const z = s.view.zoom
  for (const o of s.design.objects) {
    if (!o.visible) continue
    const col = CAT_COLORS[o.category] || '#475569'
    drawObjectShape(ctx, o)
    ctx.setLineDash([4 / z, 3 / z]); ctx.strokeStyle = col; ctx.lineWidth = 1.6 / z; ctx.stroke(); ctx.setLineDash([])
    if (z > 1.4 && o.points.length) {
      let minY = Infinity, minX = 0
      for (const p of o.points) if (p[1] < minY) { minY = p[1]; minX = p[0] }
      const label = `${o.category}${o.meta?.confidence != null ? ' ' + Math.round(o.meta.confidence * 100) + '%' : ''}`
      ctx.font = `${10 / z}px sans-serif`
      const tw = ctx.measureText(label).width
      ctx.fillStyle = col; ctx.fillRect(minX - 1 / z, minY - 14 / z, tw + 6 / z, 13 / z)
      ctx.fillStyle = '#fff'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillText(label, minX + 2 / z, minY - 7.5 / z)
    }
  }
}

function drawSelection(ctx: CanvasRenderingContext2D, s: RenderState) {
  const z = s.view.zoom
  for (const o of s.design.objects) {
    if (!s.selection.includes(o.id) && s.hover !== o.id) continue
    const trans = s.transient && s.transient.ids.includes(o.id) ? s.transient.xf : null
    ctx.save()
    if (trans) { ctx.translate(trans.ox + trans.dx, trans.oy + trans.dy); ctx.rotate((trans.rot * Math.PI) / 180); ctx.scale(trans.sx, trans.sy); ctx.translate(-trans.ox, -trans.oy) }
    drawObjectShape(ctx, o)
    const sel = s.selection.includes(o.id)
    ctx.strokeStyle = sel ? '#1d6fe8' : 'rgba(29,111,232,0.55)'; ctx.lineWidth = (sel ? 1.8 : 1.2) / z
    if (sel) ctx.setLineDash([5 / z, 3 / z])
    ctx.stroke(); ctx.setLineDash([])
    if (sel && s.show.vectors === false && o.points.length < 40) {
      ctx.fillStyle = '#fff'
      o.points.forEach(p => { ctx.beginPath(); ctx.rect(p[0] - 2 / z, p[1] - 2 / z, 4 / z, 4 / z); ctx.fill(); ctx.stroke() })
    }
    ctx.restore()
  }
}

export function handlePositions(box: BBox, z: number): { id: string; x: number; y: number }[] {
  const { x, y, w, h } = box
  return [
    { id: 'nw', x, y }, { id: 'n', x: x + w / 2, y }, { id: 'ne', x: x + w, y },
    { id: 'e', x: x + w, y: y + h / 2 }, { id: 'se', x: x + w, y: y + h }, { id: 's', x: x + w / 2, y: y + h },
    { id: 'sw', x, y: y + h }, { id: 'w', x, y: y + h / 2 }, { id: 'rot', x: x + w / 2, y: y - ROT_OFFSET / z },
  ]
}

function drawHandles(ctx: CanvasRenderingContext2D, s: RenderState, vp: Viewport) {
  if (!s.selBox || !s.selection.length) return
  let b = s.selBox
  if (s.transient) {
    const t = s.transient.xf
    const pts = [[b.x, b.y], [b.x + b.w, b.y], [b.x + b.w, b.y + b.h], [b.x, b.y + b.h]].map(p => applyXf(p as Pt, t))
    const xs = pts.map(p => p[0]), ys = pts.map(p => p[1])
    b = { x: Math.min(...xs), y: Math.min(...ys), w: Math.max(...xs) - Math.min(...xs), h: Math.max(...ys) - Math.min(...ys), cx: 0, cy: 0 }
  }
  const z = s.view.zoom
  const tl = worldToScreen(s.view, vp, [b.x, b.y])
  const W = b.w * z, H = b.h * z
  ctx.strokeStyle = '#1d6fe8'; ctx.lineWidth = 1; ctx.setLineDash([4, 3]); ctx.strokeRect(tl[0], tl[1], W, H); ctx.setLineDash([])
  const hs = handlePositions({ ...b }, z)
  ctx.beginPath(); const top = worldToScreen(s.view, vp, [b.x + b.w / 2, b.y]); const rot = worldToScreen(s.view, vp, [hs[8].x, hs[8].y])
  ctx.moveTo(top[0], top[1]); ctx.lineTo(rot[0], rot[1]); ctx.strokeStyle = '#1d6fe8'; ctx.stroke()
  hs.forEach(hd => {
    const p = worldToScreen(s.view, vp, [hd.x, hd.y])
    ctx.fillStyle = '#fff'; ctx.strokeStyle = '#1d6fe8'; ctx.lineWidth = 1.4
    ctx.beginPath()
    if (hd.id === 'rot') ctx.arc(p[0], p[1], HANDLE / 2 + 1, 0, Math.PI * 2)
    else ctx.rect(p[0] - HANDLE / 2, p[1] - HANDLE / 2, HANDLE, HANDLE)
    ctx.fill(); ctx.stroke()
  })
  ctx.fillStyle = '#1d6fe8'; ctx.font = '10.5px sans-serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'top'
  ctx.fillText(`${b.w.toFixed(1)} × ${b.h.toFixed(1)} mm`, tl[0], tl[1] + H + 5)
}

/** Click tool: outline of the candidate element (filled with its thread colour) and the clicked points. */
function drawMagic(ctx: CanvasRenderingContext2D, s: RenderState) {
  const m = s.magic
  if (!m) return
  const z = s.view.zoom
  const c = m.result?.candidates[m.idx]
  if (c) {
    const o = c.object
    ctx.beginPath(); pathOf(ctx, o.points, true); for (const h of o.holes) pathOf(ctx, h, true)
    ctx.globalAlpha = 0.45; ctx.fillStyle = o.color; ctx.fill('evenodd'); ctx.globalAlpha = 1
    ctx.lineWidth = 3.5 / z; ctx.strokeStyle = '#ffffff'; ctx.stroke()
    ctx.lineWidth = 1.8 / z; ctx.setLineDash([5 / z, 3 / z]); ctx.strokeStyle = '#d01fd0'; ctx.stroke(); ctx.setLineDash([])
  }
  for (const [x, y, l] of m.points) {
    ctx.beginPath(); ctx.arc(x, y, 5 / z, 0, Math.PI * 2)
    ctx.fillStyle = l ? '#16a34a' : '#e5484d'; ctx.fill(); ctx.lineWidth = 1.5 / z; ctx.strokeStyle = '#fff'; ctx.stroke()
    ctx.beginPath(); ctx.moveTo(x - 2.5 / z, y); ctx.lineTo(x + 2.5 / z, y); if (l) { ctx.moveTo(x, y - 2.5 / z); ctx.lineTo(x, y + 2.5 / z) }
    ctx.stroke()
  }
}

function drawDraft(ctx: CanvasRenderingContext2D, s: RenderState) {
  const d = s.draft
  if (!d) return
  const z = s.view.zoom
  ctx.strokeStyle = '#1d6fe8'; ctx.lineWidth = 1.5 / z; ctx.setLineDash([4 / z, 3 / z])
  ctx.fillStyle = 'rgba(29,111,232,0.12)'
  ctx.beginPath()
  if (d.kind === 'rect' && d.pts.length === 2) { const [a, b] = d.pts; ctx.rect(a[0], a[1], b[0] - a[0], b[1] - a[1]) }
  else if (d.kind === 'ellipse' && d.pts.length === 2) { const [a, b] = d.pts; ctx.ellipse((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, Math.abs(b[0] - a[0]) / 2, Math.abs(b[1] - a[1]) / 2, 0, 0, Math.PI * 2) }
  else if (d.kind === 'line') { pathOf(ctx, d.pts, false); ctx.strokeStyle = '#e5484d'; ctx.lineWidth = 2 / z; ctx.stroke(); ctx.setLineDash([]); return }
  else {
    const pts = d.cursor ? [...d.pts, d.cursor] : d.pts
    pathOf(ctx, pts, !!d.closed && pts.length > 2)
  }
  ctx.fill(); ctx.stroke(); ctx.setLineDash([])
  if (d.kind === 'poly' || d.kind === 'path') {
    d.pts.forEach((p, i) => { ctx.beginPath(); ctx.arc(p[0], p[1], (i === 0 ? 4.5 : 3) / z, 0, Math.PI * 2); ctx.fillStyle = i === 0 ? '#e5484d' : '#fff'; ctx.fill(); ctx.stroke() })
  }
}

function arrow(ctx: CanvasRenderingContext2D, c: Pt, a: number, L: number, z: number, col: string) {
  const dx = Math.cos(a) * L, dy = -Math.sin(a) * L
  ctx.beginPath(); ctx.moveTo(c[0] - dx, c[1] - dy); ctx.lineTo(c[0] + dx, c[1] + dy)
  const hx = c[0] + dx, hy = c[1] + dy, h = 5 / z, ang = Math.atan2(dy, dx)
  ctx.moveTo(hx, hy); ctx.lineTo(hx - Math.cos(ang - 0.45) * h, hy - Math.sin(ang - 0.45) * h)
  ctx.moveTo(hx, hy); ctx.lineTo(hx - Math.cos(ang + 0.45) * h, hy - Math.sin(ang + 0.45) * h)
  ctx.strokeStyle = 'rgba(255,255,255,0.9)'; ctx.lineWidth = 3.2 / z; ctx.stroke()
  ctx.strokeStyle = col; ctx.lineWidth = 1.5 / z; ctx.stroke()
}

/** Stitch direction indicators: fixed-angle objects get an arrow, turning satin/fishbone get arrows sampled from real stitches. */
function drawDirections(ctx: CanvasRenderingContext2D, s: RenderState) {
  const z = s.view.zoom
  for (const o of s.design.objects) {
    if (!o.visible || (s.soloId && s.soloId !== o.id) || !o.closed) continue
    const b = bboxOfObjects([o])
    if (Math.max(b.w, b.h) * z < 14) continue
    const L = Math.min(Math.max(Math.min(b.w, b.h) * 0.3, 8 / z), 30 / z)
    if (ANGLED.has(o.stitchType) || (o.stitchType === 'satin' && o.followShape === false)) {
      arrow(ctx, [b.cx, b.cy], (o.angle * Math.PI) / 180, L, z, '#7c3aed')
      if (o.stitchType === 'fishbone') { ctx.fillStyle = '#7c3aed'; ctx.font = `${10 / z}px sans-serif`; ctx.fillText('vein', b.cx + 3 / z, b.cy - 3 / z) }
    } else if (o.stitchType === 'satin' || o.stitchType === 'fishbone') {
      const st = s.stitches[o.id]
      if (!st) continue
      const t = st.top, step = Math.max(2, Math.floor(t.length / 6))
      for (let i = 1; i < t.length; i += step) {
        const a = t[i - 1], c = t[i]
        if (c[2] === 1) continue
        const ang = Math.atan2(-(c[1] - a[1]), c[0] - a[0])
        arrow(ctx, [(a[0] + c[0]) / 2, (a[1] + c[1]) / 2], ang, Math.min(Math.hypot(c[0] - a[0], c[1] - a[1]) / 2, L), z, '#7c3aed')
      }
    }
  }
}

/** Needle penetrations: one dot per stitch point (only when zoomed in enough to see individual stitches). */
function drawNeedles(ctx: CanvasRenderingContext2D, s: RenderState) {
  const z = s.view.zoom
  if (z < 7) return
  const r = Math.max(0.06, 1.3 / z)
  ctx.fillStyle = 'rgba(10,10,10,0.75)'
  for (const o of s.design.objects) {
    if (!o.visible || (s.soloId && s.soloId !== o.id)) continue
    const st = s.stitches[o.id]
    if (!st) continue
    ctx.beginPath()
    for (const p of st.top) { ctx.moveTo(p[0] + r, p[1]); ctx.arc(p[0], p[1], r, 0, Math.PI * 2) }
    ctx.fill()
  }
}

function marker(ctx: CanvasRenderingContext2D, p: Pt, z: number, col: string, label: string, fixed: boolean) {
  ctx.beginPath(); ctx.arc(p[0], p[1], 5 / z, 0, Math.PI * 2)
  ctx.fillStyle = fixed ? col : '#fff'; ctx.fill(); ctx.strokeStyle = col; ctx.lineWidth = 2 / z; ctx.stroke()
  ctx.fillStyle = col; ctx.font = `bold ${9 / z}px sans-serif`; ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillText(label, p[0] + 7 / z, p[1])
}

/** Entry (green) and exit (red) of selected objects; filled = set explicitly, hollow = where the generator starts/ends. */
function drawEntryExit(ctx: CanvasRenderingContext2D, s: RenderState) {
  const z = s.view.zoom
  for (const o of s.design.objects) {
    if (!o.visible || !s.selection.includes(o.id)) continue
    const st = s.stitches[o.id]
    const en = o.entry ?? st?.entry, ex = o.exit ?? st?.exit
    if (en) marker(ctx, en as Pt, z, '#16a34a', 'IN', !!o.entry)
    if (ex) marker(ctx, ex as Pt, z, '#dc2626', 'OUT', !!o.exit)
  }
}

function drawEdit(ctx: CanvasRenderingContext2D, s: RenderState) {
  const o = s.design.objects.find(x => x.id === s.editId)
  if (!o) return
  const z = s.view.zoom
  const rings = [o.points, ...(o.closed ? o.holes : [])]
  ctx.lineWidth = 1.2 / z
  for (const r of rings) {
    ctx.beginPath(); pathOf(ctx, r, o.closed); ctx.strokeStyle = '#1d6fe8'; ctx.stroke()
    for (const p of r) { ctx.beginPath(); ctx.rect(p[0] - 3 / z, p[1] - 3 / z, 6 / z, 6 / z); ctx.fillStyle = '#fff'; ctx.fill(); ctx.strokeStyle = '#1d6fe8'; ctx.stroke() }
  }
  if (s.tool === 'reshape') {
    const ah = angleHandle(o, z)
    if (ah) {
      ctx.beginPath(); ctx.moveTo(ah.center[0], ah.center[1]); ctx.lineTo(ah.handle[0], ah.handle[1]); ctx.strokeStyle = '#7c3aed'; ctx.lineWidth = 1.5 / z; ctx.stroke()
      ctx.beginPath(); ctx.arc(ah.handle[0], ah.handle[1], 5 / z, 0, Math.PI * 2); ctx.fillStyle = '#7c3aed'; ctx.fill()
      ctx.fillStyle = '#7c3aed'; ctx.font = `${10 / z}px sans-serif`; ctx.fillText(`${Math.round(o.angle)}°`, ah.handle[0] + 7 / z, ah.handle[1])
    }
  }
}

function drawRegions(ctx: CanvasRenderingContext2D, s: RenderState) {
  const regs = s.design.analysis?.regions || []
  const z = s.view.zoom
  regs.forEach((r, i) => {
    const [x0, y0, x1, y1] = r.bboxMm
    ctx.setLineDash([6 / z, 4 / z]); ctx.strokeStyle = '#0ea5e9'; ctx.lineWidth = 1.5 / z; ctx.strokeRect(x0, y0, x1 - x0, y1 - y0); ctx.setLineDash([])
    ctx.fillStyle = '#0ea5e9'; ctx.font = `bold ${10 / z}px sans-serif`; ctx.textAlign = 'left'; ctx.textBaseline = 'bottom'
    ctx.fillText(`${r.label || 'region'} ${i + 1}${r.objectCount ? ` · ${r.objectCount} obj` : ''}`, x0, y0 - 2 / z)
  })
}

function drawMeasure(ctx: CanvasRenderingContext2D, s: RenderState) {
  if (!s.measure) return
  const [a, b] = s.measure, z = s.view.zoom
  const d = Math.hypot(b[0] - a[0], b[1] - a[1])
  if (d * z < 2) return
  const ang = ((Math.atan2(-(b[1] - a[1]), b[0] - a[0]) * 180) / Math.PI + 360) % 360
  ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.strokeStyle = '#f59e0b'; ctx.lineWidth = 2 / z; ctx.stroke()
  for (const p of [a, b]) { ctx.beginPath(); ctx.arc(p[0], p[1], 3 / z, 0, Math.PI * 2); ctx.fillStyle = '#f59e0b'; ctx.fill() }
  const t = `${d.toFixed(2)} mm · ${ang.toFixed(1)}° · Δx ${(b[0] - a[0]).toFixed(1)} Δy ${(b[1] - a[1]).toFixed(1)}`
  ctx.font = `bold ${11 / z}px sans-serif`
  const tw = ctx.measureText(t).width
  ctx.fillStyle = 'rgba(17,24,39,0.85)'; ctx.fillRect(b[0] + 6 / z, b[1] - 9 / z, tw + 8 / z, 16 / z)
  ctx.fillStyle = '#fff'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillText(t, b[0] + 10 / z, b[1] - 1 / z)
}

function niceStep(minMm: number) {
  const pows = [1, 2, 5, 10, 20, 50, 100, 200, 500]
  return pows.find(p => p >= minMm) || 1000
}
function drawRulers(ctx: CanvasRenderingContext2D, s: RenderState, vp: Viewport) {
  const z = s.view.zoom
  ctx.save()
  ctx.fillStyle = '#f3f4f6'; ctx.fillRect(vp.x, vp.y, vp.w, RULER); ctx.fillRect(vp.x, vp.y, RULER, vp.h)
  ctx.strokeStyle = '#cbd0d8'; ctx.lineWidth = 1
  ctx.beginPath(); ctx.moveTo(vp.x, vp.y + RULER + 0.5); ctx.lineTo(vp.x + vp.w, vp.y + RULER + 0.5); ctx.moveTo(vp.x + RULER + 0.5, vp.y); ctx.lineTo(vp.x + RULER + 0.5, vp.y + vp.h); ctx.stroke()
  const step = niceStep(46 / z), sub = step / 5
  ctx.fillStyle = '#6b7280'; ctx.strokeStyle = '#9aa1ad'; ctx.font = '9.5px sans-serif'
  const tl = screenToWorld(s.view, vp, [vp.x, vp.y]), br = screenToWorld(s.view, vp, [vp.x + vp.w, vp.y + vp.h])
  ctx.beginPath(); ctx.textAlign = 'left'; ctx.textBaseline = 'top'
  for (let x = Math.floor(tl[0] / sub) * sub; x <= br[0]; x += sub) {
    const sx = worldToScreen(s.view, vp, [x, 0])[0]
    if (sx < vp.x + RULER) continue
    const major = Math.abs(x / step - Math.round(x / step)) < 1e-6
    ctx.moveTo(sx + 0.5, vp.y + RULER); ctx.lineTo(sx + 0.5, vp.y + RULER - (major ? 9 : 4))
    if (major) ctx.fillText(String(Math.round(x)), sx + 3, vp.y + 1)
  }
  for (let y = Math.floor(tl[1] / sub) * sub; y <= br[1]; y += sub) {
    const sy = worldToScreen(s.view, vp, [0, y])[1]
    if (sy < vp.y + RULER) continue
    const major = Math.abs(y / step - Math.round(y / step)) < 1e-6
    ctx.moveTo(vp.x + RULER, sy + 0.5); ctx.lineTo(vp.x + RULER - (major ? 9 : 4), sy + 0.5)
    if (major) { ctx.save(); ctx.translate(vp.x + 2, sy - 3); ctx.rotate(-Math.PI / 2); ctx.textAlign = 'right'; ctx.fillText(String(Math.round(y)), 0, 0); ctx.restore() }
  }
  ctx.stroke()
  ctx.fillStyle = '#6b7280'; ctx.fillText('mm', vp.x + 2, vp.y + 2)
  ctx.restore()
}

function setWorld(ctx: CanvasRenderingContext2D, s: RenderState, vp: Viewport) {
  const z = s.view.zoom
  ctx.setTransform(s.dpr * z, 0, 0, s.dpr * z, s.dpr * (vp.x + vp.w / 2 - s.view.cx * z), s.dpr * (vp.y + vp.h / 2 - s.view.cy * z))
}
function setScreen(ctx: CanvasRenderingContext2D, s: RenderState) { ctx.setTransform(s.dpr, 0, 0, s.dpr, 0, 0) }

export function render(canvas: HTMLCanvasElement, s: RenderState, redraw: () => void) {
  const ctx = canvas.getContext('2d')!
  ctx.setTransform(1, 0, 0, 1, 0, 0)
  ctx.fillStyle = '#dde1e7'
  ctx.fillRect(0, 0, canvas.width, canvas.height)
  const refAlpha = s.design.reference ? s.design.reference.opacity : 0

  const sceneGenerated = (vp: Viewport) => {
    setWorld(ctx, s, vp)
    drawHoop(ctx, s)
    if (s.show.grid) drawGrid(ctx, s, vp)
    if (s.show.reference && s.compare === 'off') drawReference(ctx, s, refAlpha, redraw)
    drawGenerated(ctx, s)
    drawHoopFrame(ctx, s)
    if (s.show.regions) drawRegions(ctx, s)
    if (s.show.detection) drawDetection(ctx, s)
    if (s.show.needles && !s.simOn) drawNeedles(ctx, s)
    if (s.show.directions && !s.simOn) drawDirections(ctx, s)
    drawSelection(ctx, s)
    if (s.show.entryExit && !s.simOn) drawEntryExit(ctx, s)
    drawEdit(ctx, s)
    drawDraft(ctx, s)
    drawMagic(ctx, s)
    drawMeasure(ctx, s)
  }
  const sceneReference = (vp: Viewport) => {
    setWorld(ctx, s, vp)
    drawHoop(ctx, s)
    if (s.show.grid) drawGrid(ctx, s, vp)
    drawReference(ctx, s, 1, redraw)
    drawHoopFrame(ctx, s)
  }
  const clip = (vp: Viewport) => { setScreen(ctx, s); ctx.beginPath(); ctx.rect(vp.x, vp.y, vp.w, vp.h); ctx.clip() }

  if (s.compare === 'side') {
    const left: Viewport = { x: 0, y: 0, w: s.w / 2, h: s.h }, right = mainViewport(s)
    ctx.save(); clip(left); sceneReference(left); setScreen(ctx, s); ctx.restore()
    ctx.save(); clip(right); sceneGenerated(right); setScreen(ctx, s); drawHandles(ctx, s, right); ctx.restore()
    setScreen(ctx, s)
    ctx.fillStyle = '#111827'; ctx.fillRect(s.w / 2 - 1, 0, 2, s.h)
    label(ctx, 'ORIGINAL', 24, 26); label(ctx, 'AI-GENERATED EMBROIDERY', s.w / 2 + 24, 26)
    drawRulers(ctx, s, right)
  } else if (s.compare === 'wipe') {
    const vp = mainViewport(s)
    const wx = s.w * s.wipe
    ctx.save(); sceneReference(vp); ctx.restore()
    ctx.save(); setScreen(ctx, s); ctx.beginPath(); ctx.rect(wx, 0, s.w - wx, s.h); ctx.clip(); sceneGenerated(vp); setScreen(ctx, s); drawHandles(ctx, s, vp); ctx.restore()
    setScreen(ctx, s)
    ctx.fillStyle = '#111827'; ctx.fillRect(wx - 1, 0, 2, s.h)
    ctx.beginPath(); ctx.arc(wx, s.h / 2, 11, 0, Math.PI * 2); ctx.fillStyle = '#111827'; ctx.fill()
    ctx.fillStyle = '#fff'; ctx.font = '12px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText('↔', wx, s.h / 2)
    label(ctx, 'ORIGINAL', 24, 26); label(ctx, 'GENERATED', Math.min(wx + 12, s.w - 100), 26)
    drawRulers(ctx, s, vp)
  } else {
    const vp = mainViewport(s)
    ctx.save(); sceneGenerated(vp); setScreen(ctx, s); drawHandles(ctx, s, vp)
    if (s.marquee) {
      const a = worldToScreen(s.view, vp, s.marquee[0]), b = worldToScreen(s.view, vp, s.marquee[1])
      ctx.fillStyle = 'rgba(29,111,232,0.10)'; ctx.strokeStyle = '#1d6fe8'; ctx.lineWidth = 1; ctx.setLineDash([3, 3])
      ctx.fillRect(a[0], a[1], b[0] - a[0], b[1] - a[1]); ctx.strokeRect(a[0], a[1], b[0] - a[0], b[1] - a[1]); ctx.setLineDash([])
    }
    ctx.restore()
    drawRulers(ctx, s, vp)
  }
}

function label(ctx: CanvasRenderingContext2D, t: string, x: number, y: number) {
  ctx.font = 'bold 11px sans-serif'; const w = ctx.measureText(t).width
  ctx.fillStyle = 'rgba(17,24,39,0.82)'; ctx.fillRect(x - 6, y - 10, w + 12, 20)
  ctx.fillStyle = '#fff'; ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillText(t, x, y)
}
export { bboxOfObjects }
