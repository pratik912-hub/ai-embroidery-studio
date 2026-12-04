import { useMemo, useState } from 'react'
import { api } from '../api'
import { bboxOfObjects, IDENT } from '../geometry'
import { sortedObjects, useStore } from '../store'
import { EmbObject, Issue, Op, StitchType, Underlay } from '../types'
import { GENERIC_THREADS } from '../colors'
import { Badge, Num, Row, Section } from './ui'

export default function Inspector() {
  const { selection, design } = useStore()
  const objs = design.objects.filter(o => selection.includes(o.id))
  return <div className="inspector">{objs.length ? <ObjectProps objs={objs} /> : <DesignOverview />}</div>
}

function ObjectProps({ objs }: { objs: EmbObject[] }) {
  const st = useStore.getState()
  const o = objs[0]
  const ids = objs.map(x => x.id)
  const [rec, setRec] = useState<{ stitchType: string; reason: string; params: Record<string, any> } | null>(null)
  const { design, stitches } = useStore()
  const bb = bboxOfObjects(objs)
  const ordered = sortedObjects(design)
  const seq = ordered.findIndex(x => x.id === o.id) + 1
  const upd = (p: Partial<EmbObject>, key?: string) => st.updateObjects(ids, p, key)
  const total = objs.reduce((a, x) => a + (stitches[x.id]?.count || 0), 0)
  const isPath = !o.closed
  const m = o.meta || {}

  const doRecommend = async () => {
    try { setRec(await api.recommend(o)) } catch (e: any) { st.notify(e.message, 'error') }
  }
  const doSplit = async () => {
    try {
      const r = await api.split(o)
      const { defaultObject, newId } = await import('../geometry')
      st.commit(d => {
        const max = d.objects.reduce((a, x) => Math.max(a, x.sequence), 0)
        const kept = d.objects.filter(x => x.id !== o.id)
        const parts = r.parts.map((pts, i) => ({ ...o, id: newId(), name: `${o.name} part ${i + 1}`, points: pts, holes: [], sequence: max + i + 1, meta: { ...(o.meta || {}), source: 'manual', split: true } }))
        return { ...d, objects: [...kept, ...parts] }
      })
      st.set({ selection: [] })
      st.notify(`Split into ${r.parts.length} objects`, 'ok')
    } catch (e: any) { st.notify(e.message, 'error') }
  }
  const mirror = (axis: 'h' | 'v') => st.transform(ids, { ...IDENT(bb.cx, bb.cy), sx: axis === 'h' ? -1 : 1, sy: axis === 'v' ? -1 : 1 })
  const rotateBy = (deg: number) => st.transform(ids, { ...IDENT(bb.cx, bb.cy), rot: deg })

  return (
    <>
      <Section title={objs.length > 1 ? `${objs.length} objects selected` : 'Object properties'}>
        <Row label="Name"><input value={o.name} disabled={objs.length > 1} onChange={e => upd({ name: e.target.value }, 'name')} /></Row>
        <Row label="Category"><span className="muted">{o.category}{objs.length > 1 ? ' …' : ''}</span></Row>
        <Row label="State">
          <label className="chk"><input type="checkbox" checked={o.visible} onChange={e => upd({ visible: e.target.checked })} /> visible</label>
          <label className="chk"><input type="checkbox" checked={o.locked} onChange={e => upd({ locked: e.target.checked })} /> locked</label>
        </Row>
      </Section>
      <Section title="Geometry">
        <Row label="X"><Num value={bb.x} onCommit={v => st.setBBox(ids, { x: v })} suffix="mm" /></Row>
        <Row label="Y"><Num value={bb.y} onCommit={v => st.setBBox(ids, { y: v })} suffix="mm" /></Row>
        <Row label="Width"><Num value={bb.w} min={0.2} onCommit={v => st.setBBox(ids, { w: v })} suffix="mm" /></Row>
        <Row label="Height"><Num value={bb.h} min={0.2} onCommit={v => st.setBBox(ids, { h: v })} suffix="mm" /></Row>
        <Row label="Transform">
          <button className="mini" onClick={() => rotateBy(-15)}>⟲15°</button>
          <button className="mini" onClick={() => rotateBy(15)}>⟳15°</button>
          <button className="mini" onClick={() => rotateBy(90)}>90°</button>
          <button className="mini" onClick={() => mirror('h')} title="Mirror horizontally">⇋</button>
          <button className="mini" onClick={() => mirror('v')} title="Mirror vertically">⇅</button>
        </Row>
      </Section>
      <Section title="Stitch">
        <Row label="Stitch type">
          <select value={o.stitchType} onChange={e => upd({ stitchType: e.target.value as StitchType })}>
            <option value="satin">Satin</option><option value="fishbone">Fishbone (leaf satin)</option><option value="tatami">Tatami (fill)</option><option value="running">Running</option><option value="zigzag">Zigzag</option>
          </select>
        </Row>
        <Row label="Thread colour">
          <input type="color" value={o.color} onChange={e => upd({ color: e.target.value }, 'color')} />
          <input className="hex" value={o.color} onChange={e => /^#[0-9a-fA-F]{6}$/.test(e.target.value) && upd({ color: e.target.value.toLowerCase() })} />
        </Row>
        <div className="swatches">{GENERIC_THREADS.map(t => <button key={t.hex} title={t.name + ' (generic)'} style={{ background: t.hex }} className={o.color === t.hex ? 'on' : ''} onClick={() => upd({ color: t.hex })} />)}</div>
        {o.stitchType !== 'running' && !(o.closed && (o.stitchType === 'satin' || o.stitchType === 'fishbone') && o.followShape !== false) && (
          <Row label={o.stitchType === 'fishbone' ? 'Vein angle' : 'Angle'} hint={o.stitchType === 'fishbone' ? 'Direction of the centre vein; stitches slant towards it from both sides' : 'Stitch direction (0° = horizontal, counter-clockwise positive)'}>
            <input type="range" min={0} max={179} step={1} value={Math.round(o.angle)} onChange={e => upd({ angle: +e.target.value }, 'angle')} />
            <Num value={o.angle} step={1} min={-360} max={360} digits={1} suffix="°" width={62} onCommit={v => upd({ angle: ((v % 180) + 180) % 180 })} />
          </Row>
        )}
        {o.stitchType !== 'running' && (
          <Row label="Density" hint="Row spacing in mm. Smaller = denser. ~0.4 mm is typical; below 0.3 risks thread breaks">
            <input type="range" min={0.2} max={1.2} step={0.01} value={o.density} onChange={e => upd({ density: +e.target.value }, 'density')} />
            <Num value={o.density} step={0.01} min={0.15} max={3} suffix="mm" width={62} onCommit={v => upd({ density: v })} />
          </Row>
        )}
        {(o.stitchType === 'satin' || o.stitchType === 'tatami' || o.stitchType === 'fishbone') && (
          <Row label="Underlay">
            <select value={o.underlay} onChange={e => upd({ underlay: e.target.value as Underlay })}>
              <option value="none">None</option><option value="center">Centre walk</option><option value="edge">Edge walk</option><option value="zigzag">Zigzag</option>
            </select>
          </Row>
        )}
        <Row label="Stitch length" hint="Tatami: max stitch length. Running: stitch length. Satin: unused (width sets it)">
          <Num value={o.stitchLength} step={0.1} min={0.5} max={12} suffix="mm" onCommit={v => upd({ stitchLength: v })} />
        </Row>
        {(isPath || o.stitchType === 'zigzag') && <Row label="Stroke width"><Num value={o.strokeWidth} step={0.1} min={0.3} max={12} suffix="mm" onCommit={v => upd({ strokeWidth: v })} /></Row>}
        {o.closed && (o.stitchType === 'satin' || o.stitchType === 'fishbone') && (
          <Row label="Turning" hint="Stitches turn with the shape: each stitch is perpendicular to the shape's curved centre line (like professional turning satin). Off = one fixed angle.">
            <label className="chk"><input type="checkbox" checked={o.followShape !== false} onChange={e => upd({ followShape: e.target.checked })} /> follow shape curve</label>
          </Row>
        )}
        {o.closed && (o.stitchType === 'satin' || o.stitchType === 'fishbone') && o.followShape !== false && <Row label="Split at" hint="Split satin: stitches longer than this are broken into staggered pieces (prevents snagging on wide shapes)"><Num value={o.satinSplit ?? 7} step={0.5} min={2} max={12} suffix="mm" onCommit={v => upd({ satinSplit: v })} /></Row>}
        {o.stitchType === 'fishbone' && <Row label="Slant" hint="How far the stitches lean towards the tip"><Num value={o.fishboneSlant ?? 35} step={5} min={0} max={70} digits={0} suffix="°" onCommit={v => upd({ fishboneSlant: v })} /></Row>}
        {(o.stitchType === 'satin' || o.stitchType === 'fishbone') && <Row label="Pull comp." hint="Extends satin stitches at both edges to offset fabric pull"><Num value={o.pullComp} step={0.05} min={0} max={1} suffix="mm" onCommit={v => upd({ pullComp: v })} /></Row>}
        <Row label="Sequence" hint="Position in stitching order">
          <Num value={seq} digits={0} step={1} min={1} max={ordered.length} onCommit={v => {
            const order = ordered.filter(x => x.id !== o.id).map(x => x.id)
            order.splice(Math.max(0, Math.min(order.length, v - 1)), 0, o.id)
            st.applyOps([{ kind: 'setSequence', order }])
          }} />
          <span className="muted">of {ordered.length}</span>
        </Row>
        <Row label="Stitches"><b>{total.toLocaleString()}</b><span className="muted"> {objs.length > 1 ? 'in selection' : stitches[o.id] ? `· ${stitches[o.id].length.toFixed(0)} mm of thread path` : ''}</span></Row>
      </Section>
      <Section title="AI stitch recommendation" right={<Badge kind="rule-based" />}>
        <div className="row"><button className="btn sm" onClick={doRecommend}>Recommend for “{o.name}”</button>
          {!isPath && objs.length === 1 && <button className="btn sm" onClick={doSplit} title="Split fused lobes (e.g. touching petals) into separate objects">Separate lobes</button>}</div>
        {rec && (
          <div className="note">
            <b>{rec.stitchType}</b> — {rec.reason}
            <div><button className="btn sm primary" onClick={() => { upd({ stitchType: rec.stitchType as StitchType, ...rec.params } as any); setRec(null) }}>Apply</button></div>
          </div>
        )}
        {m.stitchReason && <div className="muted small">Pipeline chose: {m.stitchReason}{m.angleSource ? ` · angle from ${m.angleSource}` : ''}</div>}
        {m.reason && <div className="muted small">Identified as <b>{o.category}</b> ({m.source}, confidence {Math.round((m.confidence ?? 0) * 100)}%): {m.reason}{m.texture ? ` · ${m.texture} texture` : ''}{m.motifGroup ? ` · motif group ${m.motifGroup}` : ''}</div>}
      </Section>
      <div className="row pad">
        <button className="btn sm" onClick={() => st.duplicate(ids)}>Duplicate</button>
        <button className="btn sm danger" onClick={() => st.deleteObjects(ids)}>Delete</button>
      </div>
    </>
  )
}

function DesignOverview() {
  const { design, check } = useStore()
  const st = useStore.getState()
  const a = design.analysis
  const stats = check?.stats
  const issues = check?.issues || []
  const [sel, setSel] = useState<Set<string>>(new Set())
  const [showStages, setShowStages] = useState(false)
  const m = design.machine
  const setM = (p: Partial<typeof m>) => st.commit(d => ({ ...d, machine: { ...d.machine, ...p } }), 'machine')
  const apply = (list: Issue[]) => {
    const ops: Op[] = list.flatMap(i => i.fix?.ops || [])
    if (!ops.length) return
    st.applyOps(ops, `Applied ${list.filter(i => i.fix).length} correction(s)`)
    setSel(new Set())
  }
  const fixable = issues.filter(i => i.fix)
  const counts = { error: issues.filter(i => i.severity === 'error').length, warn: issues.filter(i => i.severity === 'warn').length, info: issues.filter(i => i.severity === 'info').length }
  return (
    <>
      <Section title="AI analysis" right={a ? <Badge kind={a.source} /> : undefined}>
        {!a && <div className="muted small">No image analysis yet. Use <b>AI Digitize</b> to analyse a reference image. Objects you draw manually are labelled “manual”.</div>}
        {a && (
          <>
            <div className="small">{a.summary}</div>
            <div className="swatchrow">{a.palette.map(c => <span key={c} className="sw big" style={{ background: c }} title={c} />)}</div>
            <div className="thumbs">
              {a.segmentationPreview && <figure><img src={a.segmentationPreview} /><figcaption>colour segmentation</figcaption></figure>}
              {a.foregroundMask && <figure><img src={a.foregroundMask} /><figcaption>detected foreground</figcaption></figure>}
            </div>
            <button className="linkbtn" onClick={() => setShowStages(!showStages)}>{showStages ? 'Hide' : 'Show'} pipeline stages ({a.stages.length})</button>
            {showStages && (
              <table className="stages"><tbody>
                {a.stages.map(s => (
                  <tr key={s.stage}><td><b>{s.stage}</b><br /><span className="muted">{s.method}</span>{s.detail && <div>{s.detail}</div>}{s.limitation && <div className="warn-text">⚠ {s.limitation}</div>}</td><td><Badge kind={s.source} /><br /><span className="muted">{s.ms} ms</span></td></tr>
                ))}
              </tbody></table>
            )}
          </>
        )}
      </Section>
      <Section title="Design statistics">
        {stats ? (
          <table className="stats"><tbody>
            <tr><td>Total stitches</td><td><b>{stats.stitches.toLocaleString()}</b></td></tr>
            <tr><td>Objects</td><td><b>{stats.objects}</b></td></tr>
            <tr><td>Thread colours</td><td><b>{stats.threadColors}</b> <span className="swatchrow inline">{stats.colors.map(c => <span key={c} className="sw" style={{ background: c }} />)}</span></td></tr>
            <tr><td>Size</td><td><b>{stats.widthMm} × {stats.heightMm} mm</b></td></tr>
            <tr><td>Jumps / trims / colour changes</td><td>{stats.jumps} / {stats.trims} / {stats.colorChanges}</td></tr>
            <tr><td>Longest stitch</td><td>{stats.maxStitchMm} mm</td></tr>
            <tr><td>Thread length <em>(estimate)</em></td><td>≈ {stats.estThreadM} m</td></tr>
            <tr><td>Production time <em>(estimate)</em></td><td>≈ {stats.estMinutes} min</td></tr>
          </tbody></table>
        ) : <div className="muted small">Statistics appear once stitches are generated.</div>}
        {stats && <div className="muted tiny">{stats.estimateNote}</div>}
      </Section>
      <Section title={`Quality warnings (${counts.error} errors · ${counts.warn} warnings · ${counts.info} tips)`} right={<Badge kind="rule-based" />}>
        {!issues.length && <div className="muted small">{design.objects.length ? '✓ No issues found by the rule-based checker.' : 'Nothing to check yet.'}</div>}
        {issues.map(i => (
          <div key={i.id} className={'issue ' + i.severity}>
            <div className="ih">
              {i.fix && <input type="checkbox" checked={sel.has(i.id)} onChange={e => { const n = new Set(sel); e.target.checked ? n.add(i.id) : n.delete(i.id); setSel(n) }} />}
              <span className="sev">{i.severity === 'error' ? '⛔' : i.severity === 'warn' ? '⚠' : '💡'}</span> <b>{i.title}</b>
            </div>
            <div className="small">{i.message}</div>
            <div className="row">
              {i.objectIds.length > 0 && <button className="mini" onClick={() => st.select(i.objectIds)}>select</button>}
              {i.fix && <button className="mini primary" onClick={() => apply([i])}>{i.fix.label}</button>}
            </div>
          </div>
        ))}
        {fixable.length > 0 && (
          <div className="row pad">
            <button className="btn sm" disabled={!sel.size} onClick={() => apply(issues.filter(i => sel.has(i.id)))}>Apply selected ({sel.size})</button>
            <button className="btn sm" onClick={() => setSel(new Set(fixable.map(i => i.id)))}>Select all fixable</button>
          </div>
        )}
      </Section>
      <Section title="Machine settings" open={false}>
        <div className="muted tiny">Generic profile. Nothing here claims compatibility with a specific machine model.</div>
        <Row label="Name"><input value={m.name} onChange={e => setM({ name: e.target.value })} /></Row>
        <Row label="Manufacturer"><input value={m.manufacturer} onChange={e => setM({ manufacturer: e.target.value })} /></Row>
        <Row label="Hoop (W×H)"><Num value={m.hoopWidth} step={10} min={20} digits={0} suffix="mm" width={70} onCommit={v => setM({ hoopWidth: v })} /><Num value={m.hoopHeight} step={10} min={20} digits={0} suffix="mm" width={70} onCommit={v => setM({ hoopHeight: v })} /></Row>
        <Row label="Max design"><Num value={m.maxWidth} step={10} min={10} digits={0} suffix="mm" width={70} onCommit={v => setM({ maxWidth: v })} /><Num value={m.maxHeight} step={10} min={10} digits={0} suffix="mm" width={70} onCommit={v => setM({ maxHeight: v })} /></Row>
        <Row label="Needles"><Num value={m.needles} step={1} min={1} max={30} digits={0} onCommit={v => setM({ needles: v })} /></Row>
        <Row label="Output format"><select value={m.format} onChange={e => setM({ format: e.target.value })}>{['dst', 'pes', 'exp', 'jef', 'vp3', 'svg'].map(f => <option key={f}>{f}</option>)}</select></Row>
        <Row label="Max stitch"><Num value={m.maxStitchLength} step={0.1} min={2} max={12.1} suffix="mm" onCommit={v => setM({ maxStitchLength: v })} /></Row>
        <Row label="Max stitches"><Num value={m.maxStitches} step={10000} min={1000} digits={0} onCommit={v => setM({ maxStitches: v })} /></Row>
        <Row label="Speed"><Num value={m.speedSpm} step={50} min={100} digits={0} suffix="spm" onCommit={v => setM({ speedSpm: v })} /></Row>
        <div className="muted tiny">Thread colours loaded on needles: use the Threads tab.</div>
      </Section>
    </>
  )
}
