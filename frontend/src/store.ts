import { create } from 'zustand'
import { api, DigitizeParams, DigitizeResult } from './api'
import { bboxOfObjects, defaultObject, IDENT, newId, Xf, xfObject, xfStitches } from './geometry'
import { Analysis, CheckResult, Design, EmbObject, Machine, Op, StitchData, Tool } from './types'

export const DEFAULT_MACHINE: Machine = {
  name: 'Generic multi-needle machine (editable)', manufacturer: 'Generic', hoopWidth: 200, hoopHeight: 200, maxWidth: 180, maxHeight: 180, needles: 15,
  threadColors: [], format: 'dst', maxStitchLength: 12.1, maxStitches: 150000, maxJumps: 60, maxTrims: 60, trimDistance: 8, speedSpm: 600,
}
export const emptyDesign = (): Design => ({ name: 'Untitled', objects: [], machine: { ...DEFAULT_MACHINE }, reference: null, analysis: null, fabric: 'Cotton (medium)' })

export const sigOf = (o: EmbObject) => JSON.stringify([o.points, o.closed, o.holes, o.stitchType, o.angle, o.density, o.underlay, o.stitchLength, o.strokeWidth, o.pullComp, o.followShape, o.fishboneSlant, o.satinSplit])

export interface ViewState { zoom: number; cx: number; cy: number }
export interface Show { reference: boolean; vectors: boolean; stitches: boolean; detection: boolean; grid: boolean; jumps: boolean; realistic: boolean }
export interface Sim { on: boolean; playing: boolean; pos: number; speed: number }
export type RightTab = 'inspector' | 'assistant' | 'pattern' | 'threads'

interface State {
  design: Design
  selection: string[]
  past: Design[]
  future: Design[]
  stitches: Record<string, StitchData>
  stitchSig: Record<string, string>
  check: CheckResult | null
  tool: Tool
  shapeMode: 'rect' | 'ellipse' | 'polygon'
  digitizeMode: 'fill' | 'column' | 'run'
  digitizeSmooth: boolean
  pathStitch: 'satin' | 'running' | 'zigzag'
  view: ViewState
  show: Show
  compare: 'off' | 'wipe' | 'side'
  wipe: number
  sim: Sim
  soloId: string | null
  dialog: string | null
  rightTab: RightTab
  busy: string | null
  toast: { msg: string; kind: 'info' | 'error' | 'ok' } | null
  health: any
  cursor: [number, number] | null
  template: string
  dirty: boolean
  lastCoalesce: { key: string; t: number } | null

  set: (p: Partial<State>) => void
  notify: (msg: string, kind?: 'info' | 'error' | 'ok') => void
  commit: (fn: (d: Design) => Design, coalesce?: string) => void
  undo: () => void
  redo: () => void
  select: (ids: string[], additive?: boolean) => void
  updateObjects: (ids: string[], props: Partial<EmbObject>, coalesce?: string) => void
  addObjects: (objs: EmbObject[], select?: boolean) => void
  deleteObjects: (ids: string[]) => void
  duplicate: (ids: string[]) => void
  transform: (ids: string[], xf: Xf) => void
  setBBox: (ids: string[], b: { x?: number; y?: number; w?: number; h?: number }) => void
  applyOps: (ops: Op[], label?: string) => void
  moveSequence: (id: string, dir: -1 | 1) => void
  newProject: () => void
  loadProject: (p: any) => void
  projectJSON: () => any
  digitize: (file: File | null, p: DigitizeParams) => Promise<void>
  syncStitches: () => Promise<void>
  runCheck: () => Promise<void>
  fit: (w: number, h: number) => void
}

let inflight = new Set<string>()
let checkTimer: any = null

export const useStore = create<State>((set, get) => ({
  design: emptyDesign(), selection: [], past: [], future: [], stitches: {}, stitchSig: {}, check: null,
  tool: 'select', shapeMode: 'rect', digitizeMode: 'fill', digitizeSmooth: true, pathStitch: 'satin',
  view: { zoom: 3, cx: 0, cy: 0 },
  show: { reference: true, vectors: false, stitches: true, detection: false, grid: true, jumps: false, realistic: true },
  compare: 'off', wipe: 0.5, sim: { on: false, playing: false, pos: 0, speed: 1 },
  soloId: null, dialog: null, rightTab: 'inspector', busy: null, toast: null, health: null, cursor: null, template: 'Petal', dirty: false, lastCoalesce: null,

  set: p => set(p),
  notify: (msg, kind = 'info') => { set({ toast: { msg, kind } }); setTimeout(() => { if (get().toast?.msg === msg) set({ toast: null }) }, kind === 'error' ? 7000 : 3500) },

  commit: (fn, coalesce) => {
    const s = get()
    const now = Date.now()
    const merge = coalesce && s.lastCoalesce && s.lastCoalesce.key === coalesce && now - s.lastCoalesce.t < 900
    const past = merge ? s.past : [...s.past.slice(-79), s.design]
    set({ design: fn(s.design), past, future: [], dirty: true, lastCoalesce: coalesce ? { key: coalesce, t: now } : null })
  },
  undo: () => {
    const s = get()
    if (!s.past.length) return
    const prev = s.past[s.past.length - 1]
    set({ design: prev, past: s.past.slice(0, -1), future: [s.design, ...s.future].slice(0, 80), selection: s.selection.filter(id => prev.objects.some(o => o.id === id)), lastCoalesce: null, dirty: true })
  },
  redo: () => {
    const s = get()
    if (!s.future.length) return
    const nxt = s.future[0]
    set({ design: nxt, future: s.future.slice(1), past: [...s.past, s.design], selection: s.selection.filter(id => nxt.objects.some(o => o.id === id)), lastCoalesce: null, dirty: true })
  },
  select: (ids, additive) => {
    const s = get()
    set({ selection: additive ? Array.from(new Set([...s.selection.filter(i => !ids.includes(i)), ...ids.filter(i => !s.selection.includes(i))])) : ids })
  },
  updateObjects: (ids, props, coalesce) => get().commit(d => ({ ...d, objects: d.objects.map(o => (ids.includes(o.id) ? { ...o, ...props } : o)) }), coalesce),
  addObjects: (objs, sel = true) => {
    get().commit(d => {
      const max = d.objects.reduce((m, o) => Math.max(m, o.sequence), -1)
      return { ...d, objects: [...d.objects, ...objs.map((o, i) => ({ ...o, sequence: max + 1 + i }))] }
    })
    if (sel) set({ selection: objs.map(o => o.id) })
  },
  deleteObjects: ids => {
    const del = ids.filter(id => !get().design.objects.find(o => o.id === id)?.locked)
    if (!del.length) return
    get().commit(d => ({ ...d, objects: d.objects.filter(o => !del.includes(o.id)) }))
    set({ selection: get().selection.filter(i => !del.includes(i)) })
  },
  duplicate: ids => {
    const src = get().design.objects.filter(o => ids.includes(o.id))
    const copies = src.map(o => ({ ...o, id: newId(), name: o.name + ' copy', points: o.points.map(p => [p[0] + 4, p[1] + 4] as [number, number]), holes: o.holes.map(h => h.map(p => [p[0] + 4, p[1] + 4] as [number, number])), locked: false }))
    get().addObjects(copies)
  },
  transform: (ids, xf) => {
    const s = get()
    const pure = xf.rot === 0 && xf.sx === 1 && xf.sy === 1
    const newStitches = { ...s.stitches }
    const newSig = { ...s.stitchSig }
    s.commit(d => ({
      ...d,
      objects: d.objects.map(o => {
        if (!ids.includes(o.id) || o.locked) return o
        const n = xfObject(o, xf)
        const st = s.stitches[o.id]
        if (st) {
          newStitches[o.id] = { ...st, underlay: xfStitches(st.underlay, xf), top: xfStitches(st.top, xf) }
          if (pure) newSig[o.id] = sigOf(n)
        }
        return n
      }),
    }))
    set({ stitches: newStitches, stitchSig: newSig })
  },
  setBBox: (ids, b) => {
    const objs = get().design.objects.filter(o => ids.includes(o.id))
    const bb = bboxOfObjects(objs)
    if (!objs.length) return
    const nw = b.w ?? bb.w, nh = b.h ?? bb.h
    get().transform(ids, { ox: bb.x, oy: bb.y, sx: bb.w > 1e-6 ? Math.max(nw, 0.2) / bb.w : 1, sy: bb.h > 1e-6 ? Math.max(nh, 0.2) / bb.h : 1, rot: 0, dx: (b.x ?? bb.x) - bb.x, dy: (b.y ?? bb.y) - bb.y })
  },
  applyOps: (ops, label) => {
    const s = get()
    let sel = s.selection
    let dialog: string | null = null
    let touched = 0
    const mkDesign = (d: Design): Design => {
      let objects = d.objects
      for (const op of ops) {
        if (op.kind === 'set') {
          const ids = new Set(op.ids)
          objects = objects.map(o => (ids.has(o.id) ? { ...o, ...op.props } : o))
          touched += ids.size
        } else if (op.kind === 'scaleProp') {
          const ids = op.ids ? new Set(op.ids) : null
          objects = objects.map(o => {
            if ((ids && !ids.has(o.id)) || (op.types && !op.types.includes(o.stitchType))) return o
            touched++
            return { ...o, [op.prop]: Math.round((o[op.prop] as number) * op.factor * 100) / 100 }
          })
        } else if (op.kind === 'setSequence') {
          const pos = new Map(op.order.map((id, i) => [id, i]))
          objects = objects.map(o => (pos.has(o.id) ? { ...o, sequence: pos.get(o.id)! } : o))
          touched++
        } else if (op.kind === 'delete') {
          objects = objects.filter(o => !op.ids.includes(o.id))
          sel = sel.filter(i => !op.ids.includes(i))
          touched += op.ids.length
        } else if (op.kind === 'select') {
          sel = op.ids
        } else if (op.kind === 'openDialog') {
          dialog = op.dialog
        } else if (op.kind === 'fitToHoop') {
          const bb = bboxOfObjects(objects.filter(o => o.visible))
          const lw = Math.min(d.machine.hoopWidth, d.machine.maxWidth) * 0.97, lh = Math.min(d.machine.hoopHeight, d.machine.maxHeight) * 0.97
          const sc = Math.min(lw / Math.max(bb.w, 1e-6), lh / Math.max(bb.h, 1e-6), 1)
          const xf: Xf = { ox: bb.cx, oy: bb.cy, sx: sc, sy: sc, rot: 0, dx: -bb.cx, dy: -bb.cy }
          objects = objects.map(o => xfObject(o, xf))
          touched++
        }
      }
      return { ...d, objects }
    }
    if (ops.some(o => !['select', 'openDialog'].includes(o.kind))) s.commit(mkDesign)
    else mkDesign(s.design)
    set({ selection: sel, ...(dialog ? { dialog } : {}) })
    if (label) get().notify(label, 'ok')
  },
  moveSequence: (id, dir) => {
    const objs = [...get().design.objects].sort((a, b) => a.sequence - b.sequence)
    const i = objs.findIndex(o => o.id === id), j = i + dir
    if (i < 0 || j < 0 || j >= objs.length) return
    ;[objs[i], objs[j]] = [objs[j], objs[i]]
    get().applyOps([{ kind: 'setSequence', order: objs.map(o => o.id) }])
  },
  newProject: () => {
    inflight = new Set()
    set({ design: emptyDesign(), selection: [], past: [], future: [], stitches: {}, stitchSig: {}, check: null, soloId: null, sim: { on: false, playing: false, pos: 0, speed: 1 }, dirty: false, view: { zoom: 3, cx: 0, cy: 0 } })
  },
  projectJSON: () => ({ schema: 'ai-embroidery-studio/project', version: 1, savedAt: new Date().toISOString(), design: get().design }),
  loadProject: p => {
    const d = p?.design ?? p
    if (!d || !Array.isArray(d.objects)) throw new Error('Not a valid project file')
    const base = emptyDesign()
    inflight = new Set()
    set({
      design: { ...base, ...d, machine: { ...base.machine, ...(d.machine || {}) }, objects: d.objects.map((o: any) => defaultObject({ ...o })) },
      selection: [], past: [], future: [], stitches: {}, stitchSig: {}, check: null, soloId: null, dirty: false,
    })
  },
  digitize: async (file, p) => {
    set({ busy: 'Analysing image (background removal, segmentation, region detection, stitch generation)…' })
    try {
      const r: DigitizeResult = file ? await api.digitize(file, p) : await api.digitizeSample(p)
      const name = file ? file.name.replace(/\.[^.]+$/, '') : 'Demo floral'
      get().commit(d => ({
        ...d, name: d.objects.length ? d.name : name,
        objects: r.objects.map(o => defaultObject(o)),
        reference: { dataUrl: r.reference.dataUrl, widthMm: r.reference.widthMm, heightMm: r.reference.heightMm, opacity: 0.55 },
        analysis: { ...(r.analysis as Analysis), source: (r.source as any) },
      }))
      set({ selection: [], stitches: {}, stitchSig: {}, show: { ...get().show, reference: true, stitches: true }, rightTab: 'inspector' })
      get().notify(`${r.objects.length} objects created (${r.source}). Review and edit them.`, 'ok')
    } catch (e: any) {
      get().notify('Digitize failed: ' + e.message, 'error')
    } finally { set({ busy: null }) }
  },
  syncStitches: async () => {
    const s = get()
    const dirtyObjs = s.design.objects.filter(o => { const g = sigOf(o); return s.stitchSig[o.id] !== g && !inflight.has(o.id + g) })
    // cleanup removed objects
    const ids = new Set(s.design.objects.map(o => o.id))
    if (Object.keys(s.stitches).some(k => !ids.has(k))) {
      const st = { ...s.stitches }; Object.keys(st).forEach(k => { if (!ids.has(k)) delete st[k] })
      set({ stitches: st })
    }
    if (!dirtyObjs.length) return
    const reqSig: Record<string, string> = {}
    dirtyObjs.forEach(o => { reqSig[o.id] = sigOf(o); inflight.add(o.id + reqSig[o.id]) })
    try {
      const r = await api.stitch(dirtyObjs)
      const cur = get()
      const st = { ...cur.stitches }, sg = { ...cur.stitchSig }
      for (const [id, res] of Object.entries(r.results)) {
        const o = cur.design.objects.find(x => x.id === id)
        if (o && sigOf(o) === reqSig[id]) { st[id] = res; sg[id] = reqSig[id] }
      }
      set({ stitches: st, stitchSig: sg })
    } catch (e: any) {
      get().notify('Stitch generation failed: ' + e.message, 'error')
    } finally {
      dirtyObjs.forEach(o => inflight.delete(o.id + reqSig[o.id]))
    }
    // loop if more changed meanwhile
    const c2 = get()
    if (c2.design.objects.some(o => c2.stitchSig[o.id] !== sigOf(o))) setTimeout(() => get().syncStitches(), 30)
    else get().runCheck()
  },
  runCheck: async () => {
    clearTimeout(checkTimer)
    checkTimer = setTimeout(async () => {
      const d = get().design
      if (!d.objects.length) { set({ check: null }); return }
      try { set({ check: await api.check({ name: d.name, objects: d.objects, machine: d.machine }) }) } catch { /* backend may be restarting */ }
    }, 350)
  },
  fit: (w, h) => {
    const d = get().design
    const mw = d.machine.hoopWidth, mh = d.machine.hoopHeight
    set({ view: { zoom: Math.max(0.5, Math.min((w - 90) / mw, (h - 90) / mh)), cx: 0, cy: 0 } })
  },
}))

export const sortedObjects = (d: Design) => [...d.objects].sort((a, b) => a.sequence - b.sequence)
export { IDENT }
