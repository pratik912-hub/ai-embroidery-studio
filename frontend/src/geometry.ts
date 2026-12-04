import { EmbObject, Pt } from './types'

export interface BBox { x: number; y: number; w: number; h: number; cx: number; cy: number }
export function bboxOfPts(pts: Pt[]): BBox {
  let a = Infinity, b = Infinity, c = -Infinity, d = -Infinity
  for (const [x, y] of pts) { if (x < a) a = x; if (y < b) b = y; if (x > c) c = x; if (y > d) d = y }
  if (!isFinite(a)) return { x: 0, y: 0, w: 0, h: 0, cx: 0, cy: 0 }
  return { x: a, y: b, w: c - a, h: d - b, cx: (a + c) / 2, cy: (b + d) / 2 }
}
export function bboxOfObjects(objs: EmbObject[]): BBox {
  return bboxOfPts(objs.flatMap(o => o.points))
}

/** Affine transform: scale about (ox,oy), rotate about (ox,oy) by deg (screen CW positive), then translate. */
export interface Xf { ox: number; oy: number; sx: number; sy: number; rot: number; dx: number; dy: number }
export const IDENT = (ox = 0, oy = 0): Xf => ({ ox, oy, sx: 1, sy: 1, rot: 0, dx: 0, dy: 0 })
export function applyXf(p: Pt, t: Xf): Pt {
  const r = (t.rot * Math.PI) / 180, c = Math.cos(r), s = Math.sin(r)
  const x = (p[0] - t.ox) * t.sx, y = (p[1] - t.oy) * t.sy
  return [t.ox + t.dx + x * c - y * s, t.oy + t.dy + x * s + y * c]
}
export function xfObject(o: EmbObject, t: Xf): EmbObject {
  // keep the *stitch direction* meaningful after rotation (angle is CCW-positive, screen rotation is CW-positive)
  const flip = t.sx * t.sy < 0
  let angle = o.angle - t.rot
  if (flip) angle = -angle
  return { ...o, points: o.points.map(p => applyXf(p, t)), holes: o.holes.map(h => h.map(p => applyXf(p, t))), angle: ((angle % 180) + 180) % 180 }
}
export function xfStitches(pts: [number, number, number][], t: Xf): [number, number, number][] {
  return pts.map(p => { const q = applyXf([p[0], p[1]], t); return [q[0], q[1], p[2]] })
}

export function pointInPoly(p: Pt, poly: Pt[]) {
  let inside = false
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j]
    if (yi > p[1] !== yj > p[1] && p[0] < ((xj - xi) * (p[1] - yi)) / (yj - yi) + xi) inside = !inside
  }
  return inside
}
export function distToSeg(p: Pt, a: Pt, b: Pt) {
  const dx = b[0] - a[0], dy = b[1] - a[1]
  const l = dx * dx + dy * dy
  let t = l ? ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l : 0
  t = Math.max(0, Math.min(1, t))
  return Math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy))
}
export function hitObject(o: EmbObject, p: Pt, tolMm: number) {
  if (o.closed) {
    if (pointInPoly(p, o.points) && !o.holes.some(h => pointInPoly(p, h))) return true
    for (let i = 0; i < o.points.length; i++) if (distToSeg(p, o.points[i], o.points[(i + 1) % o.points.length]) < tolMm) return true
    return false
  }
  const tol = Math.max(tolMm, o.strokeWidth / 2)
  for (let i = 0; i + 1 < o.points.length; i++) if (distToSeg(p, o.points[i], o.points[i + 1]) < tol) return true
  return false
}
export function polyArea(pts: Pt[]) {
  let a = 0
  for (let i = 0; i < pts.length; i++) { const [x1, y1] = pts[i], [x2, y2] = pts[(i + 1) % pts.length]; a += x1 * y2 - x2 * y1 }
  return Math.abs(a) / 2
}

/** Catmull-Rom smoothing of clicked points (manual digitizing "curve" mode). */
export function smoothPath(pts: Pt[], closed: boolean, seg = 8): Pt[] {
  if (pts.length < 3) return pts
  const n = pts.length, out: Pt[] = []
  const get = (i: number) => (closed ? pts[(i + n) % n] : pts[Math.max(0, Math.min(n - 1, i))])
  const last = closed ? n : n - 1
  for (let i = 0; i < last; i++) {
    const p0 = get(i - 1), p1 = get(i), p2 = get(i + 1), p3 = get(i + 2)
    for (let k = 0; k < seg; k++) {
      const t = k / seg, t2 = t * t, t3 = t2 * t
      out.push([0, 1].map(d => 0.5 * (2 * p1[d] + (-p0[d] + p2[d]) * t + (2 * p0[d] - 5 * p1[d] + 4 * p2[d] - p3[d]) * t2 + (-p0[d] + 3 * p1[d] - 3 * p2[d] + p3[d]) * t3)) as Pt)
    }
  }
  if (!closed) out.push(pts[n - 1])
  return out
}

export function ellipsePts(cx: number, cy: number, rx: number, ry: number, n = 36): Pt[] {
  return Array.from({ length: n }, (_, i) => { const a = (i / n) * Math.PI * 2; return [cx + Math.cos(a) * rx, cy + Math.sin(a) * ry] as Pt })
}

/** Built-in shape templates, all ~20 mm sized, centred on origin. */
export const TEMPLATES: Record<string, () => Pt[]> = {
  Circle: () => ellipsePts(0, 0, 8, 8),
  Square: () => [[-8, -8], [8, -8], [8, 8], [-8, 8]],
  Petal: () => smoothPath([[0, 11], [5, 4], [5.5, -3], [0, -11], [-5.5, -3], [-5, 4]], true, 6),
  Leaf: () => smoothPath([[0, -12], [6, -4], [5, 5], [0, 12], [-5, 5], [-6, -4]], true, 6),
  Heart: () => smoothPath([[0, 9], [-9, 0], [-7, -7], [0, -4], [7, -7], [9, 0]], true, 6),
  Star: () => Array.from({ length: 10 }, (_, i) => { const a = (i / 10) * Math.PI * 2 - Math.PI / 2, r = i % 2 ? 4.5 : 10; return [Math.cos(a) * r, Math.sin(a) * r] as Pt }),
  Teardrop: () => smoothPath([[0, -11], [5, 0], [4, 7], [0, 10], [-4, 7], [-5, 0]], true, 6),
}

let _id = 0
export function newId() { return 'n' + Date.now().toString(36) + (_id++).toString(36) }

export function defaultObject(over: Partial<EmbObject>): EmbObject {
  return {
    id: newId(), name: 'Object', category: 'shape', stitchType: 'tatami', points: [], closed: true, holes: [], color: '#d45287', angle: 45, density: 0.4,
    underlay: 'none', stitchLength: 3.5, strokeWidth: 2, pullComp: 0.2, sequence: 0, locked: false, visible: true, meta: { source: 'manual' }, ...over,
  }
}
