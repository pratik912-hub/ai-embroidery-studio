import { useMemo, useState } from 'react'
import { api } from '../api'
import { GENERIC_THREADS, nearest } from '../colors'
import { useStore } from '../store'
import { Num, Row, Section } from './ui'

interface Fabric { name: string; density: number; pullComp: number; stitchLength: number }
const DEFAULT_FABRICS: Fabric[] = [
  { name: 'Cotton (medium)', density: 0.4, pullComp: 0.2, stitchLength: 3.5 },
  { name: 'Silk / georgette (light)', density: 0.5, pullComp: 0.15, stitchLength: 3.0 },
  { name: 'Chiffon / net (very light)', density: 0.55, pullComp: 0.12, stitchLength: 2.8 },
  { name: 'Velvet / pile', density: 0.38, pullComp: 0.3, stitchLength: 3.5 },
  { name: 'Denim / canvas (heavy)', density: 0.35, pullComp: 0.25, stitchLength: 4.0 },
]
const load = <T,>(k: string, d: T): T => { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : d } catch { return d } }
const save = (k: string, v: unknown) => { try { localStorage.setItem(k, JSON.stringify(v)) } catch { /* ignore */ } }

export default function ThreadsPanel() {
  const { design, selection, check, stitches } = useStore()
  const st = useStore.getState()
  const [fabrics, setFabrics] = useState<Fabric[]>(() => load('aes.fabrics', DEFAULT_FABRICS))
  const [palettes, setPalettes] = useState<Record<string, string[]>>(() => load('aes.palettes', { 'My palette': [] }))
  const [pal, setPal] = useState(Object.keys(palettes)[0])
  const [target, setTarget] = useState(4)
  const [newColor, setNewColor] = useState('#c99a2e')
  const fab = fabrics.find(f => f.name === design.fabric) || fabrics[0]

  const usage = useMemo(() => {
    const m = new Map<string, { n: number; objs: string[] }>()
    design.objects.forEach(o => { const c = o.color.toLowerCase(); const e = m.get(c) || { n: 0, objs: [] }; e.n += stitches[o.id]?.count || 0; e.objs.push(o.id); m.set(c, e) })
    return [...m.entries()].sort((a, b) => b[1].n - a[1].n)
  }, [design.objects, stitches])

  const recolorAll = (from: string, to: string) => st.applyOps([{ kind: 'set', ids: design.objects.filter(o => o.color.toLowerCase() === from).map(o => o.id), props: { color: to } }])
  const setFab = (f: Fabric[]) => { setFabrics(f); save('aes.fabrics', f) }
  const updFab = (p: Partial<Fabric>) => setFab(fabrics.map(f => (f.name === fab.name ? { ...f, ...p } : f)))
  const applyFab = () => {
    const isFill = (t: string) => t === 'satin' || t === 'tatami' || t === 'fishbone'
    const ids = design.objects.filter(o => isFill(o.stitchType)).map(o => o.id)
    st.applyOps([
      { kind: 'set', ids, props: { density: fab.density } },
      { kind: 'set', ids: design.objects.filter(o => o.stitchType === 'satin' || o.stitchType === 'fishbone').map(o => o.id), props: { pullComp: fab.pullComp } },
      { kind: 'set', ids: design.objects.filter(o => o.stitchType === 'tatami').map(o => o.id), props: { stitchLength: fab.stitchLength } },
    ], `Applied "${fab.name}" preset to ${ids.length} objects`)
  }
  const reduce = async () => {
    const d = st.design
    try {
      const r = await api.assistant(`reduce thread colors to ${target}`, { name: d.name, objects: d.objects, machine: d.machine }, [], [])
      st.applyOps(r.ops as any, r.message)
    } catch (e: any) { st.notify(e.message, 'error') }
  }
  const palColors = palettes[pal] || []
  const setPalColors = (c: string[]) => { const n = { ...palettes, [pal]: c }; setPalettes(n); save('aes.palettes', n) }

  return (
    <div className="inspector">
      <Section title="Thread colours in this design">
        {!usage.length && <div className="muted small">No objects yet.</div>}
        {usage.map(([hex, e]) => {
          const near = nearest(hex, GENERIC_THREADS)
          return (
            <div key={hex} className="thread">
              <input type="color" value={hex} onChange={ev => recolorAll(hex, ev.target.value)} title="Change this colour in all its objects" />
              <div className="tinfo" onClick={() => st.select(e.objs)} title="Select all objects with this colour"><b>{hex}</b><br /><span className="muted tiny">{e.objs.length} obj · {e.n.toLocaleString()} st · ≈ {near.name}</span></div>
              <button className="mini" title={`Snap to nearest generic chart colour (${near.name})`} onClick={() => recolorAll(hex, near.hex)}>snap</button>
            </div>
          )
        })}
        <Row label="Reduce to"><Num value={target} digits={0} step={1} min={1} max={30} onCommit={setTarget} /><button className="btn sm" onClick={reduce} disabled={!usage.length}>Merge colours</button></Row>
        <div className="row"><button className="btn sm" disabled={!usage.length} onClick={() => usage.forEach(([hex]) => { const n = nearest(hex, GENERIC_THREADS).hex; if (n !== hex) recolorAll(hex, n) })}>Snap all to generic chart</button></div>
        <div className="muted tiny">The chart is a generic set of ~40 colours, <b>not</b> a brand thread catalogue (Madeira/Isacord/…). Match real spools by eye or with your own chart.</div>
      </Section>
      <Section title="Suggested colours" open={!!design.analysis}>
        {design.analysis ? (
          <>
            <div className="muted small">From the reference image (segmentation cluster centres):</div>
            <div className="swatchrow">{design.analysis.palette.map(c => <button key={c} className="sw big" style={{ background: c }} title={`${c}\nclick: apply to selection`} onClick={() => selection.length && st.updateObjects(selection, { color: c })} />)}</div>
          </>
        ) : <div className="muted small">Run AI Digitize to get colours extracted from the reference.</div>}
        <div className="muted small">Companion tones (math: lighter/darker of current colours):</div>
        <div className="swatchrow">{usage.slice(0, 4).flatMap(([hex]) => [shadeHex(hex, 1.25), shadeHex(hex, 0.65)]).map((c, i) => <button key={i} className="sw big" style={{ background: c }} title={c} onClick={() => selection.length && st.updateObjects(selection, { color: c })} />)}</div>
      </Section>
      <Section title="Custom palettes">
        <Row label="Palette"><select value={pal} onChange={e => setPal(e.target.value)}>{Object.keys(palettes).map(k => <option key={k}>{k}</option>)}</select>
          <button className="mini" onClick={() => { const n = prompt('New palette name'); if (n && !palettes[n]) { const p = { ...palettes, [n]: [] }; setPalettes(p); save('aes.palettes', p); setPal(n) } }}>new</button></Row>
        <div className="swatchrow">{palColors.map((c, i) => <button key={c + i} className="sw big" style={{ background: c }} title={`${c}\nclick: apply to selection · shift-click: remove`} onClick={e => { if (e.shiftKey) setPalColors(palColors.filter((_, j) => j !== i)); else if (selection.length) st.updateObjects(selection, { color: c }) }} />)}</div>
        <Row label="Add"><input type="color" value={newColor} onChange={e => setNewColor(e.target.value)} /><button className="mini" onClick={() => setPalColors([...palColors, newColor])}>add</button><button className="mini" disabled={!usage.length} onClick={() => setPalColors(Array.from(new Set([...palColors, ...usage.map(u => u[0])])))}>add design colours</button></Row>
      </Section>
      <Section title="Machine needles" open={false}>
        <div className="muted small">{design.machine.needles} needles · {design.machine.threadColors.length} loaded</div>
        <div className="swatchrow">{design.machine.threadColors.map((c, i) => <span key={i} className="sw big" style={{ background: c }} title={`Needle ${i + 1}: ${c}`}>{i + 1}</span>)}</div>
        <button className="btn sm" disabled={!check} onClick={() => st.commit(d => ({ ...d, machine: { ...d.machine, threadColors: (check?.stats.colors || []).slice(0, d.machine.needles) } }))}>Load design colours onto needles</button>
        {check && check.stats.threadColors > design.machine.needles && <div className="warn-text small">⚠ {check.stats.threadColors} colours but {design.machine.needles} needles.</div>}
      </Section>
      <Section title="Fabric presets">
        <div className="warn-box">Presets are editable starting points. They have <b>not</b> been validated by professional embroidery testing: always run a test stitch-out on the real fabric.</div>
        <Row label="Fabric"><select value={fab.name} onChange={e => st.commit(d => ({ ...d, fabric: e.target.value }))}>{fabrics.map(f => <option key={f.name}>{f.name}</option>)}</select></Row>
        <Row label="Row spacing"><Num value={fab.density} step={0.01} min={0.2} max={1} suffix="mm" onCommit={v => updFab({ density: v })} /></Row>
        <Row label="Pull comp."><Num value={fab.pullComp} step={0.05} min={0} max={1} suffix="mm" onCommit={v => updFab({ pullComp: v })} /></Row>
        <Row label="Fill st. length"><Num value={fab.stitchLength} step={0.1} min={1} max={8} suffix="mm" onCommit={v => updFab({ stitchLength: v })} /></Row>
        <div className="row">
          <button className="btn sm primary" onClick={applyFab} disabled={!design.objects.length}>Apply to all objects</button>
          <button className="btn sm" onClick={() => { const n = prompt('Preset name'); if (n && !fabrics.some(f => f.name === n)) { setFab([...fabrics, { ...fab, name: n }]); st.commit(d => ({ ...d, fabric: n })) } }}>Save as new</button>
          <button className="btn sm" onClick={() => setFab(DEFAULT_FABRICS)}>Reset</button>
        </div>
      </Section>
    </div>
  )
}
function shadeHex(h: string, f: number) {
  const n = (i: number) => Math.max(0, Math.min(255, Math.round(parseInt(h.slice(i, i + 2), 16) * f)))
  return '#' + [1, 3, 5].map(i => n(i).toString(16).padStart(2, '0')).join('')
}
