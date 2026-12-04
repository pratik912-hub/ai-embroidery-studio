import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { bboxOfObjects, defaultObject, ellipsePts, hitObject, IDENT, smoothPath, TEMPLATES, Xf } from '../geometry'
import { Draft, handlePositions, HANDLE, mainViewport, render, RenderState, screenToWorld, worldToScreen } from '../render'
import { buildStream } from '../sim'
import { sortedObjects, useStore } from '../store'
import { Pt } from '../types'

type Drag =
  | { mode: 'pan'; sx: number; sy: number; cx: number; cy: number }
  | { mode: 'move'; start: Pt; ids: string[]; moved: boolean }
  | { mode: 'resize'; start: Pt; handle: string; box: { x: number; y: number; w: number; h: number }; ids: string[] }
  | { mode: 'scale'; start: Pt; center: Pt; ids: string[] }
  | { mode: 'rotate'; start: Pt; center: Pt; ids: string[] }
  | { mode: 'marquee'; start: Pt; additive: boolean }
  | { mode: 'shape'; start: Pt }
  | { mode: 'wipe' }

const ANCHOR: Record<string, [number, number]> = { nw: [1, 1], n: [0.5, 1], ne: [0, 1], e: [0, 0.5], se: [0, 0], s: [0.5, 0], sw: [1, 0], w: [1, 0.5] }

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

  // keep stream length in the store for the sim bar
  useEffect(() => { if (stream) useStore.setState({ simLen: stream.n } as any) }, [stream])

  useEffect(() => {
    const el = wrap.current!
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }))
    ro.observe(el)
    setSize({ w: el.clientWidth, h: el.clientHeight })
    return () => ro.disconnect()
  }, [])

  // first fit
  const fitted = useRef(false)
  useEffect(() => { if (!fitted.current && size.w > 300) { s.fit(size.w, size.h); fitted.current = true } }, [size])
  useEffect(() => {
    const onFit = () => s.fit(size.w, size.h)
    window.addEventListener('aes-fit', onFit)
    return () => window.removeEventListener('aes-fit', onFit)
  }, [size, s.fit])

  const redraw = useCallback(() => setTick(t => t + 1), [])

  useEffect(() => {
    const c = canvas.current!
    const dpr = window.devicePixelRatio || 1
    c.width = Math.round(size.w * dpr); c.height = Math.round(size.h * dpr)
    c.style.width = size.w + 'px'; c.style.height = size.h + 'px'
    const rs: RenderState = {
      w: size.w, h: size.h, dpr, view, design, stitches, selection, show, compare, wipe, stream, simOn: sim.on, simPos: sim.pos, soloId,
      transient, draft, marquee, selBox, hover,
    }
    render(c, rs, redraw)
  }, [size, view, design, stitches, selection, show, compare, wipe, stream, sim.on, sim.pos, soloId, transient, draft, marquee, selBox, hover, tick])

  const vp = mainViewport({ w: size.w, h: size.h, compare })
  const pos = (e: { clientX: number; clientY: number }): Pt => {
    const r = canvas.current!.getBoundingClientRect()
    return [e.clientX - r.left, e.clientY - r.top]
  }
  const toWorld = (p: Pt) => screenToWorld(view, vp, p)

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

  const finishPoly = useCallback((d: Draft | null) => {
    if (!d) return
    const st = useStore.getState()
    const pts = d.pts
    const mk = (over: any) => { st.addObjects([defaultObject({ color: st.design.objects.at(-1)?.color || '#d45287', ...over })]); }
    if (st.tool === 'shape' && pts.length >= 3) {
      mk({ name: 'Polygon', points: pts, category: 'shape', underlay: 'none' })
    } else if (st.tool === 'path' && pts.length >= 2) {
      const run = st.pathStitch === 'running'
      mk({ name: 'Path', category: 'path', points: pts, closed: false, stitchType: st.pathStitch, strokeWidth: run ? 1 : 2.5, underlay: st.pathStitch === 'satin' ? 'center' : 'none', density: 0.4 })
    } else if (st.tool === 'digitize' && pts.length >= (st.digitizeMode === 'fill' ? 3 : 2)) {
      const m = st.digitizeMode
      const pp = st.digitizeSmooth ? smoothPath(pts, m === 'fill') : pts
      if (m === 'fill') mk({ name: 'Fill region', points: pp, stitchType: 'tatami', underlay: 'edge', category: 'shape' })
      else if (m === 'column') mk({ name: 'Satin column', points: pp, closed: false, stitchType: 'satin', strokeWidth: 3, underlay: 'center', category: 'path' })
      else mk({ name: 'Run line', points: pp, closed: false, stitchType: 'running', strokeWidth: 1, category: 'path' })
    }
    setDraft(null)
  }, [])

  const onPointerDown = (e: React.PointerEvent) => {
    canvas.current!.setPointerCapture(e.pointerId)
    const p = pos(e)
    const w = toWorld(p)
    const st = useStore.getState()
    if (e.button === 1 || e.button === 2 || tool === 'pan' || spaceDown.current) {
      if (e.button === 2 && draft) { finishPoly(draft); return }
      drag.current = { mode: 'pan', sx: p[0], sy: p[1], cx: view.cx, cy: view.cy }
      setCursorStyle('grabbing'); return
    }
    if (compare === 'wipe' && Math.abs(p[0] - size.w * wipe) < 12) { drag.current = { mode: 'wipe' }; return }
    if (compare === 'side' && p[0] < size.w / 2) return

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
        const ids = e.shiftKey ? useStore.getState().selection : already ? selection : [hit]
        const o = design.objects.find(x => x.id === hit)
        if (tool === 'rotate' && selBox) drag.current = { mode: 'rotate', start: w, center: [selBox.cx, selBox.cy], ids }
        else if (tool === 'resize' && selBox) drag.current = { mode: 'scale', start: w, center: [selBox.cx, selBox.cy], ids }
        else drag.current = { mode: 'move', start: w, ids, moved: false }
        if (o?.locked) st.notify('Object is locked (unlock it in the layer list to edit).')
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
    if (tool === 'path' || tool === 'digitize') {
      if (e.detail === 2 && draft) { finishPoly({ ...draft, pts: draft.pts.slice(0, -1).length >= 2 ? draft.pts.slice(0, -1) : draft.pts }); return }
      if (draft && draft.pts.length >= 3 && tool === 'digitize' && st.digitizeMode === 'fill' && Math.hypot(w[0] - draft.pts[0][0], w[1] - draft.pts[0][1]) < 8 / view.zoom) { finishPoly(draft); return }
      setDraft(d => ({ kind: 'path', pts: [...(d?.pts || []), w], cursor: w }))
      return
    }
    if (tool === 'add') {
      const gen = TEMPLATES[st.template]
      if (gen) {
        const pts = gen().map(q => [q[0] + w[0], q[1] + w[1]] as Pt)
        const leafy = /Leaf|Petal|Teardrop/.test(st.template)
        st.addObjects([defaultObject({ name: st.template, points: pts, category: st.template.toLowerCase(), color: leafy && st.template === 'Leaf' ? '#2f9a47' : '#d45287', underlay: 'none' })])
      }
      return
    }
  }

  const onPointerMove = (e: React.PointerEvent) => {
    const p = pos(e)
    const w = toWorld(p)
    useStore.setState({ cursor: [w[0], w[1]] })
    const d = drag.current
    if (!d) {
      if (draft && (tool === 'shape' || tool === 'path' || tool === 'digitize')) setDraft({ ...draft, cursor: w })
      if (tool === 'select') {
        const hd = hitHandle(p)
        setCursorStyle(hd ? (hd === 'rot' ? 'grab' : hd.length === 2 ? (hd === 'nw' || hd === 'se' ? 'nwse-resize' : 'nesw-resize') : hd === 'n' || hd === 's' ? 'ns-resize' : 'ew-resize') : 'default')
        const h = hd ? null : hitTop(w)
        if (h !== hover) setHover(h)
      } else if (tool === 'pan') setCursorStyle('grab')
      else if (tool === 'move') setCursorStyle('move')
      else if (['shape', 'path', 'digitize', 'add'].includes(tool)) setCursorStyle('crosshair')
      else setCursorStyle('default')
      return
    }
    if (d.mode === 'pan') {
      useStore.setState({ view: { ...view, cx: d.cx - (p[0] - d.sx) / view.zoom, cy: d.cy - (p[1] - d.sy) / view.zoom } })
    } else if (d.mode === 'wipe') {
      useStore.setState({ wipe: Math.max(0.05, Math.min(0.95, p[0] / size.w)) })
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
    if (d.mode === 'move' || d.mode === 'resize' || d.mode === 'scale' || d.mode === 'rotate') {
      if (transient) {
        const t = transient.xf
        const trivial = t.dx === 0 && t.dy === 0 && t.sx === 1 && t.sy === 1 && t.rot === 0
        if (!trivial) st.transform(transient.ids, t)
      }
      setTransient(null)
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
        const w = Math.abs(b[0] - a[0]), h = Math.abs(b[1] - a[1])
        if (w > 1 && h > 1) {
          const x0 = Math.min(a[0], b[0]), y0 = Math.min(a[1], b[1])
          const pts: Pt[] = draft.kind === 'rect' ? [[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]] : ellipsePts(x0 + w / 2, y0 + h / 2, w / 2, h / 2)
          st.addObjects([defaultObject({ name: draft.kind === 'rect' ? 'Rectangle' : 'Ellipse', points: pts, underlay: 'none', color: st.design.objects.at(-1)?.color || '#d45287' })])
        }
      }
      setDraft(null)
    }
  }

  const onWheel = (e: React.WheelEvent) => {
    const p = pos(e)
    const w0 = toWorld(p)
    const k = Math.exp(-e.deltaY * 0.0015)
    const z = Math.max(0.3, Math.min(60, view.zoom * k))
    // keep world point under cursor fixed
    const v2 = { zoom: z, cx: w0[0] - (p[0] - vp.x - vp.w / 2) / z, cy: w0[1] - (p[1] - vp.y - vp.h / 2) / z }
    useStore.setState({ view: v2 })
  }

  // keyboard handled globally in App; here only space-pan and draft keys
  useEffect(() => {
    const kd = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement
      if (t && ['INPUT', 'TEXTAREA', 'SELECT'].includes(t.tagName)) return
      if (e.code === 'Space') { spaceDown.current = true; setCursorStyle('grab'); e.preventDefault() }
      if (draft) {
        if (e.key === 'Enter') { finishPoly(draft); e.preventDefault() }
        if (e.key === 'Escape') { setDraft(null); e.stopPropagation() }
        if (e.key === 'Backspace') { setDraft(d => (d && d.pts.length > 1 ? { ...d, pts: d.pts.slice(0, -1) } : null)); e.preventDefault() }
      }
    }
    const ku = (e: KeyboardEvent) => { if (e.code === 'Space') { spaceDown.current = false; setCursorStyle('default') } }
    window.addEventListener('keydown', kd, true); window.addEventListener('keyup', ku)
    return () => { window.removeEventListener('keydown', kd, true); window.removeEventListener('keyup', ku) }
  }, [draft, finishPoly])

  useEffect(() => { setDraft(null) }, [tool, s.shapeMode, s.digitizeMode])

  const onDoubleClick = () => {
    if (draft && (tool === 'shape' && s.shapeMode === 'polygon')) finishPoly({ ...draft, pts: draft.pts.slice(0, -1).length >= 3 ? draft.pts.slice(0, -1) : draft.pts })
  }

  return (
    <div ref={wrap} className="canvas-wrap" onContextMenu={e => e.preventDefault()}>
      <canvas ref={canvas} style={{ cursor: cursorStyle, touchAction: 'none' }} onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={onPointerUp}
        onPointerLeave={() => { setHover(null); useStore.setState({ cursor: null }) }} onWheel={onWheel} onDoubleClick={onDoubleClick} />
      {!design.objects.length && !design.reference && !draft && (
        <div className="empty-hint">
          <b>Start a design</b>
          <span>Import a reference image and press <em>AI Digitize</em>, load the demo, or draw objects with the tools on the left.</span>
          <div className="row"><button className="btn primary" onClick={() => useStore.getState().set({ dialog: 'digitize' })}>Import &amp; AI Digitize…</button>
            <button className="btn" onClick={() => useStore.getState().digitize(null, { targetWidthMm: 100, maxColors: 10, minObjectMm2: 1, removeBackground: 'auto', detail: 0.6 })}>Load demo floral</button></div>
        </div>
      )}
      {draft && <div className="draft-hint">Click to add points · Double-click / Enter to finish · Backspace removes last · Esc cancels</div>}
    </div>
  )
}
