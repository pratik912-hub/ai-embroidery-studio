import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../api'
import { bboxOfObjects, defaultObject, distToSeg, ellipsePts, hitObject, IDENT, newId, polyArea, smoothPath, TEMPLATES, Xf } from '../geometry'
import { angleHandle, Draft, handlePositions, HANDLE, mainViewport, render, RenderState, screenToWorld, worldToScreen } from '../render'
import { buildStream } from '../sim'
import { sortedObjects, useStore } from '../store'
import { EmbObject, Pt } from '../types'

type Drag =
  | { mode: 'pan'; sx: number; sy: number; cx: number; cy: number }
  | { mode: 'move'; start: Pt; ids: string[]; moved: boolean }
  | { mode: 'resize'; start: Pt; handle: string; box: { x: number; y: number; w: number; h: number }; ids: string[] }
  | { mode: 'scale'; start: Pt; center: Pt; ids: string[] }
  | { mode: 'rotate'; start: Pt; center: Pt; ids: string[] }
  | { mode: 'marquee'; start: Pt; additive: boolean }
  | { mode: 'shape'; start: Pt }
  | { mode: 'wipe' }
  | { mode: 'node'; id: string; ring: number; idx: number }
  | { mode: 'entry' | 'exit'; id: string }
  | { mode: 'angle'; id: string; center: Pt }
  | { mode: 'freehand'; pts: Pt[] }
  | { mode: 'knife' | 'measure' | 'zoombox'; start: Pt }

const ANCHOR: Record<string, [number, number]> = { nw: [1, 1], n: [0.5, 1], ne: [0, 1], e: [0, 0.5], se: [0, 0], s: [0.5, 0], sw: [1, 0], w: [1, 0.5] }
const CLICK_TOOLS = ['outline', 'satin', 'tatami', 'running', 'manual', 'motif', 'applique', 'path', 'digitize']
const CLOSED_TOOLS = ['outline', 'tatami', 'applique']

/** Douglas-Peucker simplification (freehand strokes). */
function simplify(pts: Pt[], tol: number): Pt[] {
  if (pts.length < 3) return pts
  const keep = new Uint8Array(pts.length); keep[0] = keep[pts.length - 1] = 1
  const stack: [number, number][] = [[0, pts.length - 1]]
  while (stack.length) {
    const [a, b] = stack.pop()!
    let bi = -1, bd = tol
    for (let i = a + 1; i < b; i++) { const d = distToSeg(pts[i], pts[a], pts[b]); if (d > bd) { bd = d; bi = i } }
    if (bi > 0) { keep[bi] = 1; stack.push([a, bi], [bi, b]) }
  }
  return pts.filter((_, i) => keep[i])
}

export default function CanvasView() {
  const wrap = useRef<HTMLDivElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const [size, setSize] = useState({ w: 800, h: 600 })
  const [tick, setTick] = useState(0)
  const [transient, setTransient] = useState<{ ids: string[]; xf: Xf } | null>(null)
  const [draft, setDraft] = useState<Draft | null>(null)
  const [marquee, setMarquee] = useState<[Pt, Pt] | null>(null)
  const [hover, setHover] = useState<string | null>(null)
  const [cursorStyle, setCursorStyle] = useState('default')
  const drag = useRef<Drag | null>(null)
  const spaceDown = useRef(false)

  const s = useStore()
  const { design, selection, view, show, compare, wipe, sim, stitches, soloId, tool } = s
  const selObjs = useMemo(() => design.objects.filter(o => selection.includes(o.id) && o.visible), [design.objects, selection])
  const selBox = useMemo(() => (selObjs.length ? bboxOfObjects(selObjs) : null), [selObjs])
  const stream = useMemo(() => (sim.on ? buildStream(design.objects, stitches) : null), [sim.on, design.objects, stitches])
  const editObj = (tool === 'reshape' || tool === 'nodes') && selObjs.length === 1 ? selObjs[0] : null

  useEffect(() => { if (stream) useStore.setState({ simLen: stream.n } as any) }, [stream])

  useEffect(() => {
    const el = wrap.current!
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }))
    ro.observe(el)
    setSize({ w: el.clientWidth, h: el.clientHeight })
    return () => ro.disconnect()
  }, [])

  const fitted = useRef(false)
  useEffect(() => { if (!fitted.current && size.w > 300) { s.fit(size.w, size.h); fitted.current = true } }, [size])
  const zoomToBox = useCallback((b: { x: number; y: number; w: number; h: number }) => {
    const vp = mainViewport({ w: size.w, h: size.h, compare: useStore.getState().compare })
    const z = Math.max(0.3, Math.min(200, Math.min((vp.w - 60) / Math.max(b.w, 1), (vp.h - 60) / Math.max(b.h, 1))))
    useStore.setState({ view: { zoom: z, cx: b.x + b.w / 2, cy: b.y + b.h / 2 } })
  }, [size])
  useEffect(() => {
    const onFit = () => s.fit(size.w, size.h)
    const onBox = (e: Event) => zoomToBox((e as CustomEvent).detail)
    window.addEventListener('aes-fit', onFit)
    window.addEventListener('aes-zoombox', onBox)
    return () => { window.removeEventListener('aes-fit', onFit); window.removeEventListener('aes-zoombox', onBox) }
  }, [size, s.fit, zoomToBox])

  const redraw = useCallback(() => setTick(t => t + 1), [])

  useEffect(() => {
    const c = canvas.current!
    const dpr = window.devicePixelRatio || 1
    c.width = Math.round(size.w * dpr); c.height = Math.round(size.h * dpr)
    c.style.width = size.w + 'px'; c.style.height = size.h + 'px'
    const rs: RenderState = {
      w: size.w, h: size.h, dpr, view, design, stitches, selection, show, compare, wipe, stream, simOn: sim.on, simPos: sim.pos, soloId,
      transient, draft, marquee, selBox, hover, editId: editObj?.id ?? null, tool, measure: s.measure, magic: s.magic,
    }
    render(c, rs, redraw)
  }, [size, view, design, stitches, selection, show, compare, wipe, stream, sim.on, sim.pos, soloId, transient, draft, marquee, selBox, hover, tick, editObj, tool, s.measure, s.magic])

  const vp = mainViewport({ w: size.w, h: size.h, compare })
  const pos = (e: { clientX: number; clientY: number }): Pt => {
    const r = canvas.current!.getBoundingClientRect()
    return [e.clientX - r.left, e.clientY - r.top]
  }
  const toWorld = (p: Pt) => screenToWorld(view, vp, p)
  const near = (w: Pt, q: Pt | null | undefined, px = HANDLE + 1) => !!q && Math.hypot(w[0] - q[0], w[1] - q[1]) * view.zoom <= px

  const hitHandle = (p: Pt): string | null => {
    if (!selBox || !selObjs.length || sim.on) return null
    for (const h of handlePositions(selBox, view.zoom)) {
      const sp = worldToScreen(view, vp, [h.x, h.y])
      if (Math.abs(sp[0] - p[0]) <= HANDLE && Math.abs(sp[1] - p[1]) <= HANDLE) return h.id
    }
    return null
  }
  const hitTop = (w: Pt): string | null => {
    const tol = 4 / view.zoom
    const objs = sortedObjects(design).filter(o => o.visible && (!soloId || soloId === o.id)).reverse()
    for (const o of objs) if (hitObject(o, w, tol)) return o.id
    return null
  }
  const rings = (o: EmbObject): Pt[][] => [o.points, ...(o.closed ? o.holes : [])]
  const hitNode = (o: EmbObject, w: Pt) => {
    const rs = rings(o)
    for (let r = 0; r < rs.length; r++) for (let i = 0; i < rs[r].length; i++) if (near(w, rs[r][i])) return { ring: r, idx: i }
    return null
  }
  const setRing = (o: EmbObject, ring: number, pts: Pt[]): Partial<EmbObject> => (ring === 0 ? { points: pts } : { holes: o.holes.map((h, k) => (k === ring - 1 ? pts : h)) })

  const create = useCallback((over: Partial<EmbObject>, auto = false) => {
    const st = useStore.getState()
    const o = defaultObject({ color: st.design.objects.find(x => st.selection.includes(x.id))?.color || st.design.objects.at(-1)?.color || '#d45287', ...over, meta: { source: 'manual', ...(over.meta || {}) } })
    st.addObjects([o])
    if (auto) st.autoParams([o.id])
  }, [])

  const finishPoly = useCallback((d: Draft | null) => {
    if (!d) return
    const st = useStore.getState()
    const t = st.tool
    let pts = d.pts
    const closedTool = CLOSED_TOOLS.includes(t) || (t === 'digitize' && st.digitizeMode === 'fill') || t === 'shape'
    if (pts.length < (closedTool ? 3 : 2)) { setDraft(null); return }
    const smooth = (p: Pt[], closed: boolean) => (st.digitizeSmooth && p.length >= 3 ? smoothPath(p, closed) : p)
    if (t === 'shape') create({ name: 'Polygon', points: pts, category: 'shape', underlay: 'none' })
    else if (t === 'outline') create({ name: 'Outline', category: 'outline', points: smooth(pts, true), closed: true, stitchType: st.outlineStitch, stitchLength: st.outlineStitch === 'triple' ? 2.0 : 2.2, strokeWidth: 1, underlay: 'none' })
    else if (t === 'tatami') {
      pts = smooth(pts, true)
      const a = polyArea(pts)
      create({ name: 'Tatami fill', category: 'shape', points: pts, stitchType: 'tatami', angle: 45, density: 0.4, stitchLength: 3.5, pullComp: 0.2, underlay: a > 60 ? 'edge+tatami' : a > 20 ? 'edge' : 'none' })
    } else if (t === 'applique') create({ name: 'Applique', category: 'applique', points: smooth(pts, true), stitchType: 'applique', strokeWidth: 3, density: 0.4, pullComp: 0.2, underlay: 'none' })
    else if (t === 'satin') {
      const w = st.columnWidth
      create({ name: 'Satin column', category: 'path', points: smooth(pts, false), closed: false, stitchType: 'satin', strokeWidth: w, density: w < 2 ? 0.32 : 0.38, underlay: w >= 2 ? 'center' : 'none', pullComp: Math.round((0.12 + 0.03 * w) * 100) / 100 })
    } else if (t === 'running') create({ name: 'Run line', category: 'path', points: smooth(pts, false), closed: false, stitchType: 'running', stitchLength: 2.2, strokeWidth: 1 })
    else if (t === 'manual') create({ name: 'Manual stitches', category: 'manual', points: pts, closed: false, stitchType: 'manual', strokeWidth: 1 })
    else if (t === 'motif') create({ name: 'Motif run', category: 'path', points: smooth(pts, false), closed: false, stitchType: 'motif', motif: st.motifName, motifSize: st.motifSize, strokeWidth: st.motifSize })
    else if (t === 'path') {
      const run = st.pathStitch === 'running'
      create({ name: 'Path', category: 'path', points: pts, closed: false, stitchType: st.pathStitch, strokeWidth: run ? 1 : 2.5, underlay: st.pathStitch === 'satin' ? 'center' : 'none', density: 0.4 })
    } else if (t === 'digitize') {
      const m = st.digitizeMode
      const pp = smooth(pts, m === 'fill')
      if (m === 'fill') create({ name: 'Fill region', points: pp, stitchType: 'tatami', underlay: 'edge', category: 'shape' })
      else if (m === 'column') create({ name: 'Satin column', points: pp, closed: false, stitchType: 'satin', strokeWidth: 3, underlay: 'center', category: 'path' })
      else create({ name: 'Run line', points: pp, closed: false, stitchType: 'running', strokeWidth: 1, category: 'path' })
    }
    setDraft(null)
  }, [create])

  const knifeSplit = async (o: EmbObject, a: Pt, b: Pt) => {
    const st = useStore.getState()
    try {
      const r = await api.splitLine(o, [a, b])
      st.commit(d => {
        const objs: EmbObject[] = []
        for (const x of d.objects) {
          if (x.id !== o.id) { objs.push(x); continue }
          r.parts.forEach((p, i) => objs.push({ ...x, id: newId(), name: `${x.name} ${String.fromCharCode(65 + i)}`, points: p.points, holes: p.holes, entry: null, exit: null, sequence: x.sequence + i * 0.001, meta: { ...(x.meta || {}), split: true } }))
        }
        const sorted = [...objs].sort((m, n) => m.sequence - n.sequence)
        return { ...d, objects: objs.map(x => ({ ...x, sequence: sorted.indexOf(x) })) }
      })
      st.set({ selection: [] })
      st.notify(`Split "${o.name}" into ${r.parts.length} objects`, 'ok')
    } catch (e: any) { st.notify(e.message, 'error') }
  }

  const onPointerDown = (e: React.PointerEvent) => {
    canvas.current!.setPointerCapture(e.pointerId)
    const p = pos(e)
    const w = toWorld(p)
    const st = useStore.getState()
    if (tool === 'zoom' && (e.button === 2 || e.altKey)) {
      const z = Math.max(0.3, view.zoom / 1.6)
      useStore.setState({ view: { zoom: z, cx: w[0] - (p[0] - vp.x - vp.w / 2) / z, cy: w[1] - (p[1] - vp.y - vp.h / 2) / z } })
      return
    }
    if (e.button === 1 || e.button === 2 || tool === 'pan' || spaceDown.current) {
      if (e.button === 2 && draft) { finishPoly(draft); return }
      if (e.button === 2 && tool === 'nodes' && editObj && !editObj.locked) {
        const hn = hitNode(editObj, w)
        if (hn) { const r = rings(editObj)[hn.ring]; if (r.length > (editObj.closed ? 3 : 2)) st.updateObjects([editObj.id], setRing(editObj, hn.ring, r.filter((_, i) => i !== hn.idx))) }
        return
      }
      drag.current = { mode: 'pan', sx: p[0], sy: p[1], cx: view.cx, cy: view.cy }
      setCursorStyle('grabbing'); return
    }
    if (compare === 'wipe' && Math.abs(p[0] - size.w * wipe) < 12) { drag.current = { mode: 'wipe' }; return }
    if (compare === 'side' && p[0] < size.w / 2) return

    if (tool === 'reshape' || tool === 'nodes') {
      if (editObj && !editObj.locked) {
        const hn = hitNode(editObj, w)
        if (hn && tool === 'nodes' && e.altKey) {
          const r = rings(editObj)[hn.ring]
          if (r.length > (editObj.closed ? 3 : 2)) st.updateObjects([editObj.id], setRing(editObj, hn.ring, r.filter((_, i) => i !== hn.idx)))
          return
        }
        if (hn) { drag.current = { mode: 'node', id: editObj.id, ...hn }; return }
        if (tool === 'reshape') {
          const sd = stitches[editObj.id]
          if (near(w, editObj.entry ?? sd?.entry)) { drag.current = { mode: 'entry', id: editObj.id }; return }
          if (near(w, editObj.exit ?? sd?.exit)) { drag.current = { mode: 'exit', id: editObj.id }; return }
          const ah = angleHandle(editObj, view.zoom)
          if (ah && near(w, ah.handle)) { drag.current = { mode: 'angle', id: editObj.id, center: ah.center }; return }
        }
        if (tool === 'nodes') {
          const rs = rings(editObj)
          for (let r = 0; r < rs.length; r++) {
            const ring = rs[r], n = ring.length, closedRing = editObj.closed
            for (let i = 0; i < (closedRing ? n : n - 1); i++) {
              const a = ring[i], b = ring[(i + 1) % n]
              if (distToSeg(w, a, b) * view.zoom <= 6) {
                const np = [...ring.slice(0, i + 1), w, ...ring.slice(i + 1)]
                st.updateObjects([editObj.id], setRing(editObj, r, np))
                drag.current = { mode: 'node', id: editObj.id, ring: r, idx: i + 1 }
                return
              }
            }
          }
        }
      }
      const hit = hitTop(w)
      st.select(hit ? [hit] : [])
      return
    }

    if (tool === 'select' || tool === 'move' || tool === 'rotate' || tool === 'resize') {
      const hd = tool === 'select' ? hitHandle(p) : null
      if (hd && selBox) {
        const ids = selObjs.map(o => o.id)
        if (hd === 'rot') drag.current = { mode: 'rotate', start: w, center: [selBox.cx, selBox.cy], ids }
        else drag.current = { mode: 'resize', start: w, handle: hd, box: selBox, ids }
        return
      }
      const hit = hitTop(w)
      if (hit) {
        const already = selection.includes(hit)
        if (e.shiftKey) st.select([hit], true)
        else if (!already) st.select([hit])
        const ids = useStore.getState().selection
        const o = design.objects.find(x => x.id === hit)
        if (tool === 'rotate' && selBox) drag.current = { mode: 'rotate', start: w, center: [selBox.cx, selBox.cy], ids }
        else if (tool === 'resize' && selBox) drag.current = { mode: 'scale', start: w, center: [selBox.cx, selBox.cy], ids }
        else drag.current = { mode: 'move', start: w, ids, moved: false }
        if (o?.locked) st.notify('Object is locked (unlock it in the object list to edit).')
      } else if ((tool === 'rotate' || tool === 'resize') && selBox) {
        const ids = selObjs.map(o => o.id)
        drag.current = tool === 'rotate' ? { mode: 'rotate', start: w, center: [selBox.cx, selBox.cy], ids } : { mode: 'scale', start: w, center: [selBox.cx, selBox.cy], ids }
      } else {
        if (!e.shiftKey) st.select([])
        drag.current = { mode: 'marquee', start: w, additive: e.shiftKey }
        setMarquee([w, w])
      }
      return
    }
    if (tool === 'freehand') { drag.current = { mode: 'freehand', pts: [w] }; setDraft({ kind: 'path', pts: [w] }); return }
    if (tool === 'knife') {
      if (selObjs.length !== 1 || !selObjs[0].closed) { const hit = hitTop(w); st.select(hit ? [hit] : []); if (!hit) st.notify('Knife: select one closed object, then drag a line across it.'); return }
      drag.current = { mode: 'knife', start: w }; setDraft({ kind: 'line', pts: [w, w] }); return
    }
    if (tool === 'measure') { drag.current = { mode: 'measure', start: w }; st.set({ measure: [w, w] }); return }
    if (tool === 'zoom') { drag.current = { mode: 'zoombox', start: w }; setMarquee([w, w]); return }
    if (tool === 'branch') {
      if (selection.length < 2) { const hit = hitTop(w); if (hit) st.select([hit], true); else st.notify('Branching: select 2+ objects (Shift+click), then click the start point.'); return }
      if (e.shiftKey) { const hit = hitTop(w); if (hit) st.select([hit], true); return }
      st.branch(selection, w); st.set({ tool: 'select' }); return
    }
    if (tool === 'shape') {
      if (st.shapeMode === 'polygon') {
        if (draft && draft.pts.length >= 3 && Math.hypot(w[0] - draft.pts[0][0], w[1] - draft.pts[0][1]) < 8 / view.zoom) { finishPoly(draft); return }
        setDraft(d => ({ kind: 'poly', pts: [...(d?.pts || []), w], cursor: w }))
      } else {
        drag.current = { mode: 'shape', start: w }
        setDraft({ kind: st.shapeMode === 'rect' ? 'rect' : 'ellipse', pts: [w, w] })
      }
      return
    }
    if (tool === 'magic') {
      // click = new element; Shift+click = add this part too; Alt/Ctrl+click = this is NOT part of the element
      const neg = e.altKey || e.ctrlKey
      const a = toWorld([vp.x, vp.y]), b = toWorld([vp.x + vp.w, vp.y + vp.h])
      st.magicClick(w, neg ? 0 : 1, e.shiftKey || neg, [a[0], a[1], b[0], b[1]])
      return
    }
    if (CLICK_TOOLS.includes(tool)) {
      if (e.detail === 2 && draft) { finishPoly({ ...draft, pts: draft.pts.slice(0, -1).length >= 2 ? draft.pts.slice(0, -1) : draft.pts }); return }
      const closes = CLOSED_TOOLS.includes(tool) || (tool === 'digitize' && st.digitizeMode === 'fill')
      if (draft && draft.pts.length >= 3 && closes && Math.hypot(w[0] - draft.pts[0][0], w[1] - draft.pts[0][1]) < 8 / view.zoom) { finishPoly(draft); return }
      setDraft(d => ({ kind: 'path', pts: [...(d?.pts || []), w], cursor: w, closed: closes, manual: tool === 'manual' }))
      return
    }
    if (tool === 'add') {
      const gen = TEMPLATES[st.template]
      if (gen) {
        const pts = gen().map(q => [q[0] + w[0], q[1] + w[1]] as Pt)
        create({ name: st.template, points: pts, category: st.template.toLowerCase(), color: st.template === 'Leaf' ? '#2f9a47' : undefined, underlay: 'none' }, true)
      }
    }
  }

  const onPointerMove = (e: React.PointerEvent) => {
    const p = pos(e)
    const w = toWorld(p)
    useStore.setState({ cursor: [w[0], w[1]] })
    const d = drag.current
    const st = useStore.getState()
    if (!d) {
      if (draft && (tool === 'shape' || CLICK_TOOLS.includes(tool))) setDraft({ ...draft, cursor: w })
      if (tool === 'select') {
        const hd = hitHandle(p)
        setCursorStyle(hd ? (hd === 'rot' ? 'grab' : hd.length === 2 ? (hd === 'nw' || hd === 'se' ? 'nwse-resize' : 'nesw-resize') : hd === 'n' || hd === 's' ? 'ns-resize' : 'ew-resize') : 'default')
        const h = hd ? null : hitTop(w)
        if (h !== hover) setHover(h)
      } else if (tool === 'reshape' || tool === 'nodes') {
        const onNode = editObj && hitNode(editObj, w)
        setCursorStyle(onNode ? 'move' : 'default')
      } else if (tool === 'pan') setCursorStyle('grab')
      else if (tool === 'move') setCursorStyle('move')
      else if (tool === 'zoom') setCursorStyle('zoom-in')
      else setCursorStyle('crosshair')
      return
    }
    if (d.mode === 'pan') {
      useStore.setState({ view: { ...view, cx: d.cx - (p[0] - d.sx) / view.zoom, cy: d.cy - (p[1] - d.sy) / view.zoom } })
    } else if (d.mode === 'wipe') {
      useStore.setState({ wipe: Math.max(0.05, Math.min(0.95, p[0] / size.w)) })
    } else if (d.mode === 'node') {
      const o = st.design.objects.find(x => x.id === d.id)
      if (!o) return
      const ring = rings(o)[d.ring].map((q, i) => (i === d.idx ? w : q))
      st.updateObjects([o.id], setRing(o, d.ring, ring), 'reshape-' + o.id)
    } else if (d.mode === 'entry' || d.mode === 'exit') {
      st.updateObjects([d.id], { [d.mode]: [Math.round(w[0] * 100) / 100, Math.round(w[1] * 100) / 100] } as any, 'ee-' + d.id)
    } else if (d.mode === 'angle') {
      let a = (Math.atan2(-(w[1] - d.center[1]), w[0] - d.center[0]) * 180) / Math.PI
      if (e.shiftKey) a = Math.round(a / 15) * 15
      st.updateObjects([d.id], { angle: Math.round(((a % 180) + 180) % 180) }, 'angle-' + d.id)
    } else if (d.mode === 'freehand') {
      const last = d.pts[d.pts.length - 1]
      if (Math.hypot(w[0] - last[0], w[1] - last[1]) * view.zoom > 3) { d.pts.push(w); setDraft({ kind: 'path', pts: [...d.pts] }) }
    } else if (d.mode === 'knife') {
      setDraft({ kind: 'line', pts: [d.start, w] })
    } else if (d.mode === 'measure') {
      st.set({ measure: [d.start, w] })
    } else if (d.mode === 'zoombox') {
      setMarquee([d.start, w])
    } else if (d.mode === 'move') {
      let dx = w[0] - d.start[0], dy = w[1] - d.start[1]
      if (e.shiftKey) { if (Math.abs(dx) > Math.abs(dy)) dy = 0; else dx = 0 }
      d.moved = d.moved || Math.hypot(dx, dy) * view.zoom > 2
      if (d.moved) setTransient({ ids: d.ids, xf: { ...IDENT(), dx, dy } })
    } else if (d.mode === 'resize') {
      const b = d.box
      const a = ANCHOR[d.handle]
      const ax = b.x + b.w * a[0], ay = b.y + b.h * a[1]
      const hx = b.x + b.w * (1 - a[0]), hy = b.y + b.h * (1 - a[1])
      let sx = 1, sy = 1
      if (d.handle !== 'n' && d.handle !== 's') sx = (w[0] - ax) / (hx - ax || 1)
      if (d.handle !== 'e' && d.handle !== 'w') sy = (w[1] - ay) / (hy - ay || 1)
      if (e.shiftKey && d.handle.length === 2) { const u = Math.max(Math.abs(sx), Math.abs(sy)); sx = Math.sign(sx || 1) * u; sy = Math.sign(sy || 1) * u }
      sx = Math.abs(sx) < 0.02 ? 0.02 : sx; sy = Math.abs(sy) < 0.02 ? 0.02 : sy
      setTransient({ ids: d.ids, xf: { ox: ax, oy: ay, sx, sy, rot: 0, dx: 0, dy: 0 } })
    } else if (d.mode === 'scale') {
      const r0 = Math.hypot(d.start[0] - d.center[0], d.start[1] - d.center[1]) || 1
      const k = Math.max(0.05, Math.hypot(w[0] - d.center[0], w[1] - d.center[1]) / r0)
      setTransient({ ids: d.ids, xf: { ox: d.center[0], oy: d.center[1], sx: k, sy: k, rot: 0, dx: 0, dy: 0 } })
    } else if (d.mode === 'rotate') {
      let a = (Math.atan2(w[1] - d.center[1], w[0] - d.center[0]) - Math.atan2(d.start[1] - d.center[1], d.start[0] - d.center[0])) * 180 / Math.PI
      if (e.shiftKey) a = Math.round(a / 15) * 15
      setTransient({ ids: d.ids, xf: { ox: d.center[0], oy: d.center[1], sx: 1, sy: 1, rot: a, dx: 0, dy: 0 } })
    } else if (d.mode === 'marquee') {
      setMarquee([d.start, w])
    } else if (d.mode === 'shape') {
      let b = w
      if (e.shiftKey) { const m = Math.max(Math.abs(w[0] - d.start[0]), Math.abs(w[1] - d.start[1])); b = [d.start[0] + Math.sign(w[0] - d.start[0] || 1) * m, d.start[1] + Math.sign(w[1] - d.start[1] || 1) * m] }
      setDraft(dr => (dr ? { ...dr, pts: [d.start, b] } : dr))
    }
  }

  const onPointerUp = (e: React.PointerEvent) => {
    const d = drag.current
    drag.current = null
    setCursorStyle(tool === 'pan' ? 'grab' : 'default')
    if (!d) return
    const st = useStore.getState()
    const w = toWorld(pos(e))
    if (d.mode === 'move' || d.mode === 'resize' || d.mode === 'scale' || d.mode === 'rotate') {
      if (transient) {
        const t = transient.xf
        const trivial = t.dx === 0 && t.dy === 0 && t.sx === 1 && t.sy === 1 && t.rot === 0
        if (!trivial) st.transform(transient.ids, t)
      }
      setTransient(null)
    } else if (d.mode === 'freehand') {
      setDraft(null)
      const pts = simplify(d.pts, 0.25)
      if (pts.length < 2) return
      const a = pts[0], b = pts[pts.length - 1]
      const closed = pts.length >= 4 && Math.hypot(a[0] - b[0], a[1] - b[1]) < Math.max(3, 12 / view.zoom) && polyArea(pts) > 4
      if (closed) create({ name: 'Freehand fill', category: 'shape', points: smoothPath(pts.slice(0, -1), true, 4), closed: true }, true)
      else create({ name: 'Freehand line', category: 'path', points: smoothPath(pts, false, 4), closed: false, stitchType: 'running', stitchLength: 2.2, strokeWidth: 1 })
    } else if (d.mode === 'knife') {
      setDraft(null)
      if (selObjs.length === 1 && Math.hypot(w[0] - d.start[0], w[1] - d.start[1]) > 0.5) knifeSplit(selObjs[0], d.start, w)
    } else if (d.mode === 'zoombox') {
      setMarquee(null)
      const bw = Math.abs(w[0] - d.start[0]), bh = Math.abs(w[1] - d.start[1])
      if (bw * view.zoom > 8 && bh * view.zoom > 8) zoomToBox({ x: Math.min(w[0], d.start[0]), y: Math.min(w[1], d.start[1]), w: bw, h: bh })
      else {
        const p = pos(e), z = Math.min(200, view.zoom * 1.6)
        useStore.setState({ view: { zoom: z, cx: w[0] - (p[0] - vp.x - vp.w / 2) / z, cy: w[1] - (p[1] - vp.y - vp.h / 2) / z } })
      }
    } else if (d.mode === 'marquee') {
      if (marquee) {
        const [a, b] = marquee
        const x0 = Math.min(a[0], b[0]), x1 = Math.max(a[0], b[0]), y0 = Math.min(a[1], b[1]), y1 = Math.max(a[1], b[1])
        if ((x1 - x0) * view.zoom > 3 || (y1 - y0) * view.zoom > 3) {
          const ids = design.objects.filter(o => o.visible && (!soloId || soloId === o.id)).filter(o => { const bb = bboxOfObjects([o]); return bb.x >= x0 && bb.y >= y0 && bb.x + bb.w <= x1 && bb.y + bb.h <= y1 }).map(o => o.id)
          st.select(ids, d.additive)
        }
      }
      setMarquee(null)
    } else if (d.mode === 'shape') {
      if (draft && draft.pts.length === 2) {
        const [a, b] = draft.pts
        const bw = Math.abs(b[0] - a[0]), bh = Math.abs(b[1] - a[1])
        if (bw > 1 && bh > 1) {
          const x0 = Math.min(a[0], b[0]), y0 = Math.min(a[1], b[1])
          const pts: Pt[] = draft.kind === 'rect' ? [[x0, y0], [x0 + bw, y0], [x0 + bw, y0 + bh], [x0, y0 + bh]] : ellipsePts(x0 + bw / 2, y0 + bh / 2, bw / 2, bh / 2)
          create({ name: draft.kind === 'rect' ? 'Rectangle' : 'Ellipse', points: pts, underlay: 'none' }, true)
        }
      }
      setDraft(null)
    }
  }

  const onWheel = (e: React.WheelEvent) => {
    const p = pos(e)
    const w0 = toWorld(p)
    const k = Math.exp(-e.deltaY * 0.0015)
    const z = Math.max(0.3, Math.min(200, view.zoom * k))
    useStore.setState({ view: { zoom: z, cx: w0[0] - (p[0] - vp.x - vp.w / 2) / z, cy: w0[1] - (p[1] - vp.y - vp.h / 2) / z } })
  }

  useEffect(() => {
    const kd = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement
      if (t && ['INPUT', 'TEXTAREA', 'SELECT'].includes(t.tagName)) return
      if (e.code === 'Space') { spaceDown.current = true; setCursorStyle('grab'); e.preventDefault() }
      const ms = useStore.getState()
      if (ms.tool === 'magic' && ms.magic) {
        if (e.key === 'Enter') { ms.magicAccept(); e.preventDefault(); e.stopPropagation() }
        else if (e.key === 'Tab') { ms.magicCycle(e.shiftKey ? -1 : 1); e.preventDefault(); e.stopPropagation() }
        else if (e.key === 'Escape' || e.key === 'Backspace' || e.key === 'Delete') { ms.magicCancel(); e.preventDefault(); e.stopPropagation() }
        return
      }
      if (draft) {
        if (e.key === 'Enter') { finishPoly(draft); e.preventDefault() }
        if (e.key === 'Escape') { setDraft(null); e.stopPropagation() }
        if (e.key === 'Backspace') { setDraft(d => (d && d.pts.length > 1 ? { ...d, pts: d.pts.slice(0, -1) } : null)); e.preventDefault(); e.stopPropagation() }
      }
    }
    const ku = (e: KeyboardEvent) => { if (e.code === 'Space') { spaceDown.current = false; setCursorStyle('default') } }
    window.addEventListener('keydown', kd, true); window.addEventListener('keyup', ku)
    return () => { window.removeEventListener('keydown', kd, true); window.removeEventListener('keyup', ku) }
  }, [draft, finishPoly])

  useEffect(() => { setDraft(null); if (tool !== 'measure') useStore.setState({ measure: null }); if (tool !== 'magic') useStore.setState({ magic: null }) }, [tool, s.shapeMode, s.digitizeMode])

  const onDoubleClick = () => {
    if (draft && (tool === 'shape' && s.shapeMode === 'polygon')) finishPoly({ ...draft, pts: draft.pts.slice(0, -1).length >= 3 ? draft.pts.slice(0, -1) : draft.pts })
  }

  return (
    <div ref={wrap} className="canvas-wrap" onContextMenu={e => e.preventDefault()}>
      <canvas ref={canvas} style={{ cursor: s.magic?.busy ? 'progress' : cursorStyle, touchAction: 'none' }} onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={onPointerUp}
        onPointerLeave={() => { setHover(null); useStore.setState({ cursor: null }) }} onWheel={onWheel} onDoubleClick={onDoubleClick} />
      {!design.objects.length && !design.reference && !draft && (
        <div className="empty-hint">
          <b>Start a design</b>
          <span>Import a garment photo and press <em>AI Digitize</em>, load the demo, or digitize objects with the tools on the left.</span>
          <div className="row"><button className="btn primary" onClick={() => useStore.getState().set({ dialog: 'digitize' })}>Import &amp; AI Digitize…</button>
            <button className="btn" onClick={() => useStore.getState().digitize(null, { targetWidthMm: 100, maxColors: 10, minObjectMm2: 1, removeBackground: 'auto', detail: 0.6 })}>Load demo floral</button></div>
        </div>
      )}
      {tool === 'magic' && (
        <div className="draft-hint">{s.magic?.busy ? 'AI is reading this view… (a new view takes ~1-3 s, next clicks are quick)'
          : s.magic?.result ? `Tab = bigger / smaller (${s.magic.idx + 1} of ${s.magic.result.candidates.length}) · Enter = add object · Shift+click = add a part · Alt+click = remove a part · Esc = cancel`
          : design.reference ? 'Click an element on the photo (zoom in for small ones)' : 'Import a photo first (AI Digitize) — the click tool outlines elements of the photo'}</div>
      )}
      {draft && draft.kind !== 'line' && tool !== 'freehand' && <div className="draft-hint">Click to add points · Double-click / Enter to finish{CLOSED_TOOLS.includes(tool) ? ' · click the first point to close' : ''} · Backspace removes last · Esc cancels</div>}
    </div>
  )
}
