import { create } from 'zustand'
import { api, DigitizeParams, DigitizeResult } from './api'
import { bboxOfObjects, defaultObject, IDENT, newId, Xf, xfObject, xfStitches } from './geometry'
import { Analysis, CheckResult, Design, EmbObject, Evaluation, Machine, MagicState, Op, Pt, StitchData, Tool } from './types'

export const DEFAULT_MACHINE: Machine = {
  name: 'Generic multi-needle machine (editable)', manufacturer: 'Generic', hoopWidth: 200, hoopHeight: 200, maxWidth: 180, maxHeight: 180, needles: 15,
  threadColors: [], format: 'dst', maxStitchLength: 12.1, maxStitches: 150000, maxJumps: 60, maxTrims: 60, trimDistance: 8, speedSpm: 600,
  minStitchLength: 0.3, heads: 1, tieIn: true, tieOff: true, trimAtColorChange: true, needleMap: {},
}
export const MACHINE_PRESETS: Record<string, Partial<Machine>> = {
  'Generic single-head, 15 needles': { name: 'Generic single-head 15-needle', heads: 1, needles: 15, hoopWidth: 200, hoopHeight: 200, maxWidth: 180, maxHeight: 180, speedSpm: 800 },
  'Generic multi-head, 12 heads x 9 needles': { name: 'Generic 12-head 9-needle', heads: 12, needles: 9, hoopWidth: 400, hoopHeight: 400, maxWidth: 380, maxHeight: 380, speedSpm: 700, format: 'dst' },
  'Generic multi-head, 6 heads x 12 needles': { name: 'Generic 6-head 12-needle', heads: 6, needles: 12, hoopWidth: 350, hoopHeight: 350, maxWidth: 330, maxHeight: 330, speedSpm: 750, format: 'dst' },
  'Generic single-needle (home)': { name: 'Generic single-needle', heads: 1, needles: 1, hoopWidth: 130, hoopHeight: 180, maxWidth: 126, maxHeight: 176, speedSpm: 600, format: 'pes' },
}
export const emptyDesign = (): Design => ({ name: 'Untitled', objects: [], machine: { ...DEFAULT_MACHINE }, reference: null, analysis: null, fabric: 'Cotton (medium)' })

export const sigOf = (o: EmbObject) => JSON.stringify([o.points, o.closed, o.holes, o.stitchType, o.angle, o.density, o.underlay, o.stitchLength, o.strokeWidth, o.pullComp, o.followShape, o.fishboneSlant, o.satinSplit, o.entry, o.exit, o.motif, o.motifSize, o.radialInner, o.longShort])

export interface ViewState { zoom: number; cx: number; cy: number }
export interface Show { reference: boolean; vectors: boolean; stitches: boolean; detection: boolean; grid: boolean; jumps: boolean; realistic: boolean; directions: boolean; needles: boolean; entryExit: boolean; regions: boolean }
export interface Sim { on: boolean; playing: boolean; pos: number; speed: number }
export type RightTab = 'inspector' | 'sequence' | 'assistant' | 'pattern' | 'threads'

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
  clipboard: EmbObject[]
  evaluation: Evaluation | null
  measure: [Pt, Pt] | null
  motifName: string
  motifSize: number
  columnWidth: number
  outlineStitch: 'running' | 'triple'
  fabrics: Record<string, any>
  magic: MagicState | null
  samKey: string | null
  magicMode: 'cut-new' | 'cut-existing' | 'keep'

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
  expandGroups: (ids: string[]) => string[]
  copy: (cut?: boolean) => void
  paste: () => void
  group: (ids: string[]) => void
  ungroup: (ids: string[]) => void
  autoParams: (ids?: string[]) => Promise<void>
  optimizeSequence: (ids?: string[]) => Promise<void>
  branch: (ids: string[], start: Pt) => void
  evaluate: () => Promise<void>
  magicClick: (p: Pt, label: 0 | 1, add: boolean, view: [number, number, number, number]) => Promise<void>
  magicCycle: (dir: 1 | -1) => void
  magicAccept: () => Promise<void>
  magicCancel: () => void
}

let inflight = new Set<string>()
let checkTimer: any = null

export const useStore = create<State>((set, get) => ({
  design: emptyDesign(), selection: [], past: [], future: [], stitches: {}, stitchSig: {}, check: null,
  tool: 'select', shapeMode: 'rect', digitizeMode: 'fill', digitizeSmooth: true, pathStitch: 'satin',
  view: { zoom: 3, cx: 0, cy: 0 },
  show: { reference: true, vectors: false, stitches: true, detection: false, grid: true, jumps: false, realistic: true, directions: false, needles: false, entryExit: true, regions: false },
  compare: 'off', wipe: 0.5, sim: { on: false, playing: false, pos: 0, speed: 1 },
  soloId: null, dialog: null, rightTab: 'inspector', busy: null, toast: null, health: null, cursor: null, template: 'Petal', dirty: false, lastCoalesce: null,
  clipboard: [], evaluation: null, measure: null, motifName: 'vine', motifSize: 3, columnWidth: 2.5, outlineStitch: 'triple', fabrics: {}, magic: null, samKey: null, magicMode: 'cut-new',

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
  select: (ids0, additive) => {
    const s = get()
    const ids = s.expandGroups(ids0)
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
    set({ design: emptyDesign(), selection: [], past: [], future: [], stitches: {}, stitchSig: {}, check: null, soloId: null, evaluation: null, measure: null, sim: { on: false, playing: false, pos: 0, speed: 1 }, dirty: false, view: { zoom: 3, cx: 0, cy: 0 } })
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
        reference: { dataUrl: r.reference.dataUrl, widthMm: r.reference.widthMm, heightMm: r.reference.heightMm, opacity: 0.55, originalId: r.reference.originalId, originalName: r.reference.originalName, crop: r.reference.crop ?? null },
        analysis: { ...(r.analysis as Analysis), source: (r.source as any) },
      }))
      set({ selection: [], stitches: {}, stitchSig: {}, evaluation: null, magic: null, samKey: null, show: { ...get().show, reference: true, stitches: true }, rightTab: 'inspector' })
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
      try { set({ check: await api.check({ name: d.name, objects: d.objects, machine: d.machine, fabric: d.fabric } as any) }) } catch { /* backend may be restarting */ }
    }, 350)
  },
  fit: (w, h) => {
    const d = get().design
    const mw = d.machine.hoopWidth, mh = d.machine.hoopHeight
    set({ view: { zoom: Math.max(0.5, Math.min((w - 90) / mw, (h - 90) / mh)), cx: 0, cy: 0 } })
  },
  expandGroups: ids => {
    const objs = get().design.objects
    const groups = new Set(objs.filter(o => ids.includes(o.id) && o.group).map(o => o.group))
    if (!groups.size) return ids
    return Array.from(new Set([...ids, ...objs.filter(o => o.group && groups.has(o.group)).map(o => o.id)]))
  },
  copy: cut => {
    const s = get()
    const objs = s.design.objects.filter(o => s.selection.includes(o.id))
    if (!objs.length) return
    set({ clipboard: JSON.parse(JSON.stringify(objs)) })
    if (cut) s.deleteObjects(objs.map(o => o.id))
    s.notify(`${cut ? 'Cut' : 'Copied'} ${objs.length} object(s)`)
  },
  paste: () => {
    const s = get()
    if (!s.clipboard.length) return
    const gmap: Record<string, string> = {}
    const copies = s.clipboard.map(o => ({ ...o, id: newId(), name: o.name, group: o.group ? (gmap[o.group] ||= newId()) : null, locked: false,
      points: o.points.map(p => [p[0] + 5, p[1] + 5] as Pt), holes: o.holes.map(h => h.map(p => [p[0] + 5, p[1] + 5] as Pt)),
      entry: o.entry ? [o.entry[0] + 5, o.entry[1] + 5] as Pt : null, exit: o.exit ? [o.exit[0] + 5, o.exit[1] + 5] as Pt : null }))
    s.addObjects(copies)
    set({ clipboard: copies })
  },
  group: ids => {
    if (ids.length < 2) return get().notify('Select at least two objects to group.', 'error')
    const g = newId()
    get().updateObjects(ids, { group: g })
    get().notify(`Grouped ${ids.length} objects`, 'ok')
  },
  ungroup: ids => { get().updateObjects(ids, { group: null }); get().notify('Ungrouped', 'ok') },
  autoParams: async ids => {
    const s = get()
    const target = ids && ids.length ? ids : s.design.objects.map(o => o.id)
    try {
      const r = await api.autoparams(s.design.objects.filter(o => target.includes(o.id)), s.design.fabric, target)
      const byId = new Map(r.objects.map(o => [o.id, o]))
      s.commit(d => ({ ...d, objects: d.objects.map(o => (byId.has(o.id) && !o.locked ? defaultObject({ ...o, ...byId.get(o.id)!, points: o.points, holes: o.holes }) : o)) }))
      s.notify(`Auto parameters for "${s.design.fabric}" applied to ${target.length} object(s): per-object stitch type, spacing, underlay, pull comp.`, 'ok')
    } catch (e: any) { s.notify('Auto parameters failed: ' + e.message, 'error') }
  },
  optimizeSequence: async () => {
    const s = get()
    try {
      const r = await api.optimize({ objects: s.design.objects, machine: s.design.machine, entryExit: true })
      const pos = new Map(r.order.map((id, i) => [id, i]))
      s.commit(d => ({ ...d, objects: d.objects.map(o => ({ ...o, sequence: pos.get(o.id) ?? o.sequence, ...(r.entryExit[o.id] && !o.locked ? { entry: r.entryExit[o.id].entry, exit: r.entryExit[o.id].exit } : {}) })) }))
      s.notify(`Sequence optimised + auto start/end: jumps ${r.before.jumps}→${r.after.jumps}, trims ${r.before.trims}→${r.after.trims}, colour changes ${r.before.colorChanges}→${r.after.colorChanges}`, 'ok')
    } catch (e: any) { s.notify('Optimise failed: ' + e.message, 'error') }
  },
  branch: (ids, start) => {
    const s = get()
    const objs = s.design.objects.filter(o => ids.includes(o.id) && o.visible)
    if (objs.length < 2) return s.notify('Branching: select 2 or more objects first, then click where the branch should start.', 'error')
    // nearest-neighbour chain from the clicked start point; each object enters where the previous one left
    const left = [...objs], chain: { o: EmbObject; entry: Pt; exit: Pt | null }[] = []
    let p: Pt = start
    while (left.length) {
      let bi = 0, bd = Infinity
      left.forEach((o, i) => { const q = nearestPoint(o, p); const d = Math.hypot(q[0] - p[0], q[1] - p[1]); if (d < bd) { bd = d; bi = i } })
      const o = left.splice(bi, 1)[0]
      const entry = nearestPoint(o, p)
      chain.push({ o, entry, exit: null })
      p = entry
    }
    for (let i = 0; i < chain.length - 1; i++) {
      const nxt = chain[i + 1].o
      let best: Pt = chain[i].o.points[0], bd = Infinity
      for (const q of chain[i].o.points) for (const r of nxt.points) { const d = Math.hypot(q[0] - r[0], q[1] - r[1]); if (d < bd) { bd = d; best = q } }
      chain[i].exit = best
      chain[i + 1].entry = nearestPoint(nxt, best)
    }
    const g = newId()
    const base = Math.min(...objs.map(o => o.sequence))
    const order = sortedObjects(s.design).filter(o => !ids.includes(o.id))
    const at = order.findIndex(o => o.sequence > base)
    const ins = at < 0 ? order.length : at
    const final = [...order.slice(0, ins).map(o => o.id), ...chain.map(c => c.o.id), ...order.slice(ins).map(o => o.id)]
    const pos = new Map(final.map((id, i) => [id, i]))
    const info = new Map(chain.map(c => [c.o.id, c]))
    s.commit(d => ({ ...d, objects: d.objects.map(o => (info.has(o.id) ? { ...o, group: g, entry: info.get(o.id)!.entry, exit: info.get(o.id)!.exit, sequence: pos.get(o.id)! } : { ...o, sequence: pos.get(o.id) ?? o.sequence })) }))
    s.notify(`Branched ${chain.length} objects: sequenced from the start point, entry/exit chained, grouped.`, 'ok')
  },
  evaluate: async () => {
    const s = get()
    const d = s.design
    if (!d.objects.length) return s.notify('Nothing to evaluate yet.', 'error')
    set({ busy: 'Evaluating: rendering stitches and comparing with the reference photo…' })
    try { set({ evaluation: await api.evaluate({ name: d.name, objects: d.objects, machine: d.machine, reference: d.reference, fabric: d.fabric }) }) } catch (e: any) { s.notify('Evaluation failed: ' + e.message, 'error') }
    finally { set({ busy: null }) }
  },

  // ---- click tool (SAM): click an element on the photo -> its outline -> a stitch object
  magicClick: async (p, label, add, view) => {
    const s = get()
    const ref = s.design.reference
    if (!ref) return s.notify('AI click: import a photo first (AI Digitize), the tool outlines elements of the reference photo.', 'error')
    if (s.magic?.busy) return
    if (Math.abs(p[0]) > ref.widthMm / 2 || Math.abs(p[1]) > ref.heightMm / 2) return s.notify('AI click: click on the photo.', 'error')
    const prev = add && s.magic ? s.magic.points : []
    if (!prev.length && label === 0) return s.notify('AI click: first click inside the element; Alt+click then removes parts.', 'error')
    const points: [number, number, number][] = [...prev, [p[0], p[1], label]]
    set({ magic: { points, result: s.magic && add ? s.magic.result : null, idx: s.magic && add ? s.magic.idx : 0, busy: true } })
    const palette = Array.from(new Set(s.design.objects.map(o => o.color.toLowerCase())))
    const body: any = { key: s.samKey, originalId: ref.originalId, crop: ref.crop ?? null, widthMm: ref.widthMm, heightMm: ref.heightMm, points, view, palette, fabric: s.design.fabric }
    try {
      let r
      try { r = await api.samClick(body) } catch (e: any) {
        if (e.message !== 'need-image') throw e
        r = await api.samClick({ ...body, key: null, originalId: null, dataUrl: ref.dataUrl })
      }
      if (get().magic?.points !== points) return // cancelled or superseded meanwhile
      if (!r.candidates.length) {
        set({ magic: { points, result: null, idx: 0, busy: false }, samKey: r.key })
        return get().notify('AI click: no element found here. Zoom in on it, or click nearer its centre.', 'error')
      }
      set({ magic: { points, result: r, idx: Math.max(0, r.best), busy: false }, samKey: r.key })
    } catch (e: any) {
      set({ magic: null })
      get().notify('AI click failed: ' + e.message, 'error')
    }
  },
  magicCycle: dir => {
    const m = get().magic
    if (!m?.result || m.busy) return
    const n = m.result.candidates.length
    set({ magic: { ...m, idx: (m.idx + dir + n) % n } })
  },
  magicCancel: () => set({ magic: null }),
  magicAccept: async () => {
    const s = get()
    const m = s.magic
    const c = m?.result?.candidates[m.idx]
    if (!m || !c || m.busy) return
    set({ magic: { ...m, busy: true } })
    try {
      // fit it into the design: overlap with existing fills + where it is sewn
      const r = await api.samPlace({ object: { ...c.object, id: '__new__' }, objects: s.design.objects, mode: s.magicMode, fabric: s.design.fabric })
      let n = s.design.objects.filter(o => o.meta?.source === 'ai-click').length
      const fresh = r.add.map(a => {
        const { _after, ...rest } = a
        const mine = !_after
        const o = defaultObject({ ...rest, id: newId(), name: mine ? `Click ${rest.stitchType} ${++n}` : rest.name,
          meta: { ...(rest.meta || {}), ...(mine ? { source: 'ai-click' } : {}) } })
        return { o, after: _after ?? r.afterId }
      })
      const upd = new Map(r.update.map(u => [u.id, u]))
      s.commit(d => {
        const kept = [...d.objects].filter(o => !r.remove.includes(o.id)).sort((a, b) => a.sequence - b.sequence)
          .map(o => (upd.has(o.id) ? { ...o, ...upd.get(o.id)!, entry: null, exit: null } : o))
        const order: EmbObject[] = []
        const pending = [...fresh]
        const flush = (after: string | null) => {
          let i: number
          while ((i = pending.findIndex(p => p.after === after)) >= 0) { const p = pending.splice(i, 1)[0]; order.push(p.o); flush(p.o.id) }
        }
        for (const o of kept) { order.push(o); flush(o.id) }
        pending.forEach(p => order.push(p.o)) // no anchor: sewn last
        return { ...d, objects: order.map((o, i) => ({ ...o, sequence: i })) }
      })
      const mineIds = fresh.filter((_, i) => !r.add[i]._after).map(f => f.o.id)
      set({ magic: null, selection: mineIds })
      const first = fresh[0]?.o
      s.notify(`Added ${mineIds.length > 1 ? mineIds.length + ' pieces' : `"${first?.name}"`} (${first?.stitchType}, ${first?.color}${c.object.meta?.threadMatched ? ', existing thread' : ''})`
        + (r.notes.length ? ' · ' + r.notes.join(' · ') : '') + (r.afterId ? ' · sewn next to its neighbours' : ''), 'ok')
    } catch (e: any) {
      set({ magic: { ...m, busy: false } })
      s.notify('AI click: ' + e.message, 'error')
    }
  },
}))

function nearestPoint(o: EmbObject, p: Pt): Pt {
  let best: Pt = o.points[0], bd = Infinity
  for (const q of o.points) { const d = Math.hypot(q[0] - p[0], q[1] - p[1]); if (d < bd) { bd = d; best = q } }
  return best
}

export const sortedObjects = (d: Design) => [...d.objects].sort((a, b) => a.sequence - b.sequence)
export { IDENT }
