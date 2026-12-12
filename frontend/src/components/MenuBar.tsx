import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { bboxOfObjects, IDENT } from '../geometry'
import { MACHINE_PRESETS, sortedObjects, useStore } from '../store'
import { StitchType, Tool, Underlay } from '../types'

type Item = { label: string; key?: string; run?: () => void; disabled?: boolean; checked?: boolean; sep?: false } | { sep: true }
const SEP: Item = { sep: true }

export async function saveProject(asName?: string) {
  const st = useStore.getState()
  const name = asName || st.design.name || 'Untitled'
  try {
    if (asName) st.commit(d => ({ ...d, name: asName }))
    await api.saveProject(name, st.projectJSON())
    useStore.setState({ dirty: false })
    st.notify(`Saved "${name}" to data/projects/`, 'ok')
  } catch (e: any) { st.notify('Save failed: ' + e.message, 'error') }
}

export function downloadProject() {
  const st = useStore.getState()
  const blob = new Blob([JSON.stringify(st.projectJSON())], { type: 'application/json' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob); a.download = (st.design.name || 'design') + '.aesproj.json'; document.body.appendChild(a); a.click(); a.remove()
}

export function openProjectFile() {
  const inp = document.createElement('input')
  inp.type = 'file'; inp.accept = '.json,.aesproj.json,application/json'
  inp.onchange = async () => {
    const f = inp.files?.[0]
    if (!f) return
    try { useStore.getState().loadProject(JSON.parse(await f.text())); useStore.getState().notify(`Opened ${f.name}`, 'ok') } catch (e: any) { useStore.getState().notify('Not a valid project: ' + e.message, 'error') }
  }
  inp.click()
}

export async function exportQuick(fmt: string) {
  const st = useStore.getState()
  const d = st.design
  try {
    const r = await api.exportFile({ name: d.name, objects: d.objects, machine: d.machine }, fmt)
    const bin = atob(r.dataBase64)
    const bytes = new Uint8Array(bin.length)
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i)
    if (fmt === 'worksheet') { const w = window.open(''); if (w) { w.document.write(new TextDecoder().decode(bytes)); w.document.close() } return }
    const a = document.createElement('a')
    a.href = URL.createObjectURL(new Blob([bytes], { type: r.mime })); a.download = r.filename; document.body.appendChild(a); a.click(); a.remove()
    st.notify(`${r.filename}: ${r.verification?.ok === false ? '⚠ verification mismatch' : 'written and verified by re-reading'}`, r.verification?.ok === false ? 'error' : 'ok')
  } catch (e: any) { st.notify('Export failed: ' + e.message, 'error') }
}

export default function MenuBar() {
  const [open, setOpen] = useState<string | null>(null)
  const ref = useRef<HTMLDivElement>(null)
  const s = useStore()
  const st = useStore.getState()
  const sel = s.selection
  const has = sel.length > 0
  const selObjs = s.design.objects.filter(o => sel.includes(o.id))
  const bb = selObjs.length ? bboxOfObjects(selObjs) : null
  useEffect(() => {
    const h = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) setOpen(null) }
    window.addEventListener('mousedown', h)
    return () => window.removeEventListener('mousedown', h)
  }, [])
  const tog = (k: keyof typeof s.show) => () => st.set({ show: { ...s.show, [k]: !s.show[k] } })
  const tool = (t: Tool) => () => st.set({ tool: t })
  const setType = (t: StitchType) => () => has && st.updateObjects(sel, { stitchType: t, ...(t === 'applique' ? { closed: true, strokeWidth: 3, underlay: 'none' as Underlay } : {}) })
  const order = sortedObjects(s.design).map(o => o.id)
  const moveTo = (where: 'start' | 'end') => () => {
    if (!has) return
    const rest = order.filter(id => !sel.includes(id))
    const ids = order.filter(id => sel.includes(id))
    st.applyOps([{ kind: 'setSequence', order: where === 'start' ? [...ids, ...rest] : [...rest, ...ids] }])
  }
  const scale = (prop: 'density' | 'pullComp', k: number) => () => {
    if (!has) return
    st.commit(d => ({ ...d, objects: d.objects.map(o => (sel.includes(o.id) && !o.locked ? { ...o, [prop]: Math.round(Math.max(prop === 'density' ? 0.15 : 0, o[prop] * k) * 100) / 100 } : o)) }))
  }
  const zoomBy = (k: number) => () => useStore.setState({ view: { ...s.view, zoom: Math.max(0.3, Math.min(200, s.view.zoom * k)) } })

  const menus: Record<string, Item[]> = {
    File: [
      { label: 'New project', key: '', run: () => { if (!s.dirty || confirm('Discard unsaved changes and start a new project?')) st.newProject() } },
      { label: 'Open project…', run: () => st.set({ dialog: 'open' }) },
      { label: 'Open project file (.aesproj.json)…', run: openProjectFile },
      { label: 'Save', key: 'Ctrl+S', run: () => saveProject() },
      { label: 'Save as…', run: () => { const n = prompt('Project name', s.design.name); if (n) saveProject(n) } },
      { label: 'Download project file', run: downloadProject },
      SEP,
      { label: 'Import image & AI Digitize…', run: () => st.set({ dialog: 'digitize' }) },
      { label: 'Load demo floral (synthetic)', run: () => st.digitize(null, { targetWidthMm: 100, maxColors: 10, minObjectMm2: 1, removeBackground: 'auto', detail: 0.6 }) },
      { label: 'Open original photo', disabled: !s.design.reference?.originalId, run: () => window.open('/api/uploads/' + s.design.reference!.originalId) },
      SEP,
      { label: 'Export…', run: () => st.set({ dialog: 'export' }) },
      { label: 'Export DST (Tajima)', run: () => exportQuick('dst') },
      { label: 'Export TBF (Tajima, needles)', run: () => exportQuick('tbf') },
      { label: 'Export U01 (Barudan)', run: () => exportQuick('u01') },
      { label: 'Production worksheet', run: () => exportQuick('worksheet') },
    ],
    Edit: [
      { label: 'Undo', key: 'Ctrl+Z', run: st.undo, disabled: !s.past.length },
      { label: 'Redo', key: 'Ctrl+Y', run: st.redo, disabled: !s.future.length },
      SEP,
      { label: 'Cut', key: 'Ctrl+X', run: () => st.copy(true), disabled: !has },
      { label: 'Copy', key: 'Ctrl+C', run: () => st.copy(), disabled: !has },
      { label: 'Paste', key: 'Ctrl+V', run: st.paste, disabled: !s.clipboard.length },
      { label: 'Duplicate', key: 'Ctrl+D', run: () => st.duplicate(sel), disabled: !has },
      { label: 'Delete', key: 'Del', run: () => st.deleteObjects(sel), disabled: !has },
      SEP,
      { label: 'Select all', key: 'Ctrl+A', run: () => st.select(s.design.objects.map(o => o.id)) },
      { label: 'Deselect', key: 'Esc', run: () => st.select([]) },
      { label: 'Invert selection', run: () => st.set({ selection: s.design.objects.filter(o => !sel.includes(o.id)).map(o => o.id) }) },
      { label: 'Select same colour', disabled: !has, run: () => st.set({ selection: s.design.objects.filter(o => selObjs.some(x => x.color === o.color)).map(o => o.id) }) },
      { label: 'Select same stitch type', disabled: !has, run: () => st.set({ selection: s.design.objects.filter(o => selObjs.some(x => x.stitchType === o.stitchType)).map(o => o.id) }) },
      { label: 'Select objects needing review', run: () => st.set({ selection: s.design.objects.filter(o => o.meta?.uncertain?.length).map(o => o.id) }) },
    ],
    View: [
      { label: 'Reference photo', checked: s.show.reference, run: tog('reference') },
      { label: 'Stitches', checked: s.show.stitches, run: tog('stitches') },
      { label: '3D threads (realistic)', checked: s.show.realistic, run: tog('realistic') },
      { label: 'Vector outlines', checked: s.show.vectors, run: tog('vectors') },
      { label: 'Stitch direction indicators', checked: s.show.directions, run: tog('directions') },
      { label: 'Needle points (zoom in)', checked: s.show.needles, run: tog('needles') },
      { label: 'Entry / exit points', checked: s.show.entryExit, run: tog('entryExit') },
      { label: 'Jumps / travel', checked: s.show.jumps, run: tog('jumps') },
      { label: 'Detected regions', checked: s.show.detection, run: tog('detection') },
      { label: 'Embroidery areas (analysis)', checked: s.show.regions, run: tog('regions') },
      { label: 'Grid', checked: s.show.grid, run: tog('grid') },
      SEP,
      { label: 'Compare: off', checked: s.compare === 'off', run: () => st.set({ compare: 'off' }) },
      { label: 'Compare: wipe', checked: s.compare === 'wipe', disabled: !s.design.reference, run: () => st.set({ compare: 'wipe' }) },
      { label: 'Compare: side by side', checked: s.compare === 'side', disabled: !s.design.reference, run: () => st.set({ compare: 'side' }) },
      SEP,
      { label: 'Zoom in', key: '+', run: zoomBy(1.25) },
      { label: 'Zoom out', key: '-', run: zoomBy(0.8) },
      { label: 'Zoom 1:1 (real size)', run: () => useStore.setState({ view: { ...s.view, zoom: 3.78 } }) },
      { label: 'Fit hoop', key: 'F', run: () => window.dispatchEvent(new Event('aes-fit')) },
      { label: 'Zoom to selection', disabled: !bb, run: () => bb && window.dispatchEvent(new CustomEvent('aes-zoombox', { detail: bb })) },
      SEP,
      { label: 'Stitch simulation', checked: s.sim.on, run: () => st.set({ sim: { ...s.sim, on: !s.sim.on, playing: false, pos: 0 } }) },
    ],
    Design: [
      { label: 'Evaluate (similarity · stitch quality · machine)', run: () => { st.evaluate(); st.set({ rightTab: 'inspector', selection: [] }) } },
      { label: 'Auto parameters (all objects, current fabric)', run: () => st.autoParams() },
      { label: 'Optimise sequence + auto start/end', run: () => st.optimizeSequence() },
      { label: 'Run quality check', run: () => { st.runCheck(); st.set({ rightTab: 'inspector', selection: [] }) } },
      SEP,
      { label: 'Fit design to hoop', run: () => st.applyOps([{ kind: 'fitToHoop' }], 'Design scaled to fit the hoop') },
      { label: 'Colour sequence / needle plan', run: () => st.set({ rightTab: 'sequence' }) },
      { label: 'Threads & fabric', run: () => st.set({ rightTab: 'threads' }) },
      { label: 'Rename design…', run: () => { const n = prompt('Design name', s.design.name); if (n) st.commit(d => ({ ...d, name: n })) } },
    ],
    Object: [
      { label: 'Group', key: 'Ctrl+G', disabled: sel.length < 2, run: () => st.group(sel) },
      { label: 'Ungroup', key: 'Ctrl+Shift+G', disabled: !selObjs.some(o => o.group), run: () => st.ungroup(sel) },
      { label: 'Branch selected (click start point)', disabled: sel.length < 2, run: tool('branch') },
      { label: 'Split with knife line', disabled: sel.length !== 1, run: tool('knife') },
      SEP,
      { label: 'Lock', disabled: !has, run: () => st.updateObjects(sel, { locked: true }) },
      { label: 'Unlock all', run: () => st.updateObjects(s.design.objects.map(o => o.id), { locked: false }) },
      { label: 'Hide', disabled: !has, run: () => { st.updateObjects(sel, { visible: false }); st.select([]) } },
      { label: 'Show all', run: () => st.updateObjects(s.design.objects.map(o => o.id), { visible: true }) },
      SEP,
      { label: 'Stitch earlier', disabled: sel.length !== 1, run: () => st.moveSequence(sel[0], -1) },
      { label: 'Stitch later', disabled: sel.length !== 1, run: () => st.moveSequence(sel[0], 1) },
      { label: 'Move to start of sequence', disabled: !has, run: moveTo('start') },
      { label: 'Move to end of sequence', disabled: !has, run: moveTo('end') },
      SEP,
      { label: 'Mirror horizontally', disabled: !bb, run: () => bb && st.transform(sel, { ...IDENT(bb.cx, bb.cy), sx: -1 }) },
      { label: 'Mirror vertically', disabled: !bb, run: () => bb && st.transform(sel, { ...IDENT(bb.cx, bb.cy), sy: -1 }) },
      { label: 'Rotate 90°', disabled: !bb, run: () => bb && st.transform(sel, { ...IDENT(bb.cx, bb.cy), rot: 90 }) },
    ],
    Stitch: [
      { label: 'Auto parameters for selection', disabled: !has, run: () => st.autoParams(sel) },
      SEP,
      { label: 'Satin', disabled: !has, run: setType('satin') },
      { label: 'Fishbone (leaf satin)', disabled: !has, run: setType('fishbone') },
      { label: 'Radial satin (flower head)', disabled: !has, run: setType('radial') },
      { label: 'Tatami fill', disabled: !has, run: setType('tatami') },
      { label: 'Running', disabled: !has, run: setType('running') },
      { label: 'Triple running (bean)', disabled: !has, run: setType('triple') },
      { label: 'Zigzag', disabled: !has, run: setType('zigzag') },
      { label: 'Motif run', disabled: !has, run: setType('motif') },
      { label: 'Applique', disabled: !has, run: setType('applique') },
      SEP,
      { label: 'Density +10% (tighter)', disabled: !has, run: scale('density', 1 / 1.1) },
      { label: 'Density −10% (lighter)', disabled: !has, run: scale('density', 1.1) },
      { label: 'Pull compensation +0.05 mm', disabled: !has, run: () => st.commit(d => ({ ...d, objects: d.objects.map(o => (sel.includes(o.id) ? { ...o, pullComp: Math.round((o.pullComp + 0.05) * 100) / 100 } : o)) })) },
      { label: 'Pull compensation −0.05 mm', disabled: !has, run: () => st.commit(d => ({ ...d, objects: d.objects.map(o => (sel.includes(o.id) ? { ...o, pullComp: Math.max(0, Math.round((o.pullComp - 0.05) * 100) / 100) } : o)) })) },
      { label: 'Swap entry / exit (reverse)', disabled: !has, run: () => st.commit(d => ({ ...d, objects: d.objects.map(o => (sel.includes(o.id) ? { ...o, entry: o.exit ?? (s.stitches[o.id]?.exit || null), exit: o.entry ?? (s.stitches[o.id]?.entry || null) } : o)) })) },
      { label: 'Clear entry / exit points', disabled: !has, run: () => st.updateObjects(sel, { entry: null, exit: null }) },
    ],
    Machine: [
      ...Object.keys(MACHINE_PRESETS).map(k => ({ label: 'Preset: ' + k, run: () => { st.commit(d => ({ ...d, machine: { ...d.machine, ...MACHINE_PRESETS[k] } })); st.notify(`Machine preset "${k}" (generic values: check your machine's manual)`, 'ok') } }) as Item),
      SEP,
      { label: 'Tie-in lock stitches', checked: s.design.machine.tieIn !== false, run: () => st.commit(d => ({ ...d, machine: { ...d.machine, tieIn: d.machine.tieIn === false } })) },
      { label: 'Tie-off lock stitches', checked: s.design.machine.tieOff !== false, run: () => st.commit(d => ({ ...d, machine: { ...d.machine, tieOff: d.machine.tieOff === false } })) },
      { label: 'Trim at colour change', checked: s.design.machine.trimAtColorChange !== false, run: () => st.commit(d => ({ ...d, machine: { ...d.machine, trimAtColorChange: d.machine.trimAtColorChange === false } })) },
      SEP,
      { label: 'Machine settings…', run: () => st.set({ dialog: 'machine' }) },
      { label: 'Needle plan / colour sequence', run: () => st.set({ rightTab: 'sequence' }) },
    ],
    Settings: [
      { label: 'Fabric & thread palettes', run: () => st.set({ rightTab: 'threads' }) },
      { label: 'Machine settings…', run: () => st.set({ dialog: 'machine' }) },
      { label: 'Reference opacity 30%', run: () => st.commit(d => ({ ...d, reference: d.reference ? { ...d.reference, opacity: 0.3 } : null })) },
      { label: 'Reference opacity 60%', run: () => st.commit(d => ({ ...d, reference: d.reference ? { ...d.reference, opacity: 0.6 } : null })) },
      { label: 'Clear autosave', run: () => { localStorage.removeItem('aes.autosave.v1'); st.notify('Autosave cleared') } },
    ],
    Tools: [
      { label: 'AI assistant', run: () => st.set({ rightTab: 'assistant' }) },
      { label: 'Pattern / repeat / border / mirror', run: () => st.set({ rightTab: 'pattern' }) },
      { label: 'Measure', key: 'Q', run: tool('measure') },
      { label: 'Reshape (nodes, entry/exit, angle)', key: 'N', run: tool('reshape') },
      { label: 'Freehand digitizing', key: 'B', run: tool('freehand') },
      { label: 'Manual stitch', key: 'M', run: tool('manual') },
    ],
    Help: [
      { label: 'Keyboard shortcuts', run: () => st.set({ dialog: 'shortcuts' }) },
      { label: 'What is real / rule-based / estimated', run: () => st.set({ dialog: 'about' }) },
    ],
  }
  return (
    <div className="menubar" ref={ref}>
      {Object.entries(menus).map(([name, items]) => (
        <div key={name} className={'menu' + (open === name ? ' open' : '')} onMouseEnter={() => open && setOpen(name)}>
          <button className="menutitle" onClick={() => setOpen(open === name ? null : name)}>{name}</button>
          {open === name && (
            <div className="menudrop">
              {items.map((it, i) => it.sep ? <div key={i} className="menusep" /> : (
                <button key={i} className="menuitem" disabled={it.disabled} onClick={() => { setOpen(null); it.run?.() }}>
                  <span className="mcheck">{it.checked === undefined ? '' : it.checked ? '✓' : ''}</span>
                  <span className="mlabel">{it.label}</span>
                  {it.key && <span className="mkey">{it.key}</span>}
                </button>
              ))}
            </div>
          )}
        </div>
      ))}
    </div>
  )
}
