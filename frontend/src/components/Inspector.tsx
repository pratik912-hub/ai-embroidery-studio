import { useMemo, useState } from 'react'
import { api } from '../api'
import { bboxOfObjects, IDENT } from '../geometry'
import { MACHINE_PRESETS, sortedObjects, useStore } from '../store'
import { CheckSpot, EmbObject, Issue, Op, SelfCheck, StitchType, Underlay } from '../types'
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
          <select value={o.stitchType} onChange={e => { const t = e.target.value as StitchType; upd({ stitchType: t, ...(t === 'applique' ? { closed: true, strokeWidth: Math.max(o.strokeWidth, 3) } : {}) }) }}>
            <option value="satin">Satin</option><option value="fishbone">Fishbone (leaf satin)</option><option value="radial">Radial satin (flower head)</option><option value="tatami">Tatami (fill)</option>
            <option value="running">Running</option><option value="triple">Triple running (bean)</option><option value="zigzag">Zigzag</option>
            <option value="motif">Motif run</option><option value="manual">Manual stitch</option><option value="applique">Applique</option>
          </select>
        </Row>
        <Row label="Thread colour">
          <input type="color" value={o.color} onChange={e => upd({ color: e.target.value }, 'color')} />
          <input className="hex" value={o.color} onChange={e => /^#[0-9a-fA-F]{6}$/.test(e.target.value) && upd({ color: e.target.value.toLowerCase() })} />
        </Row>
        <div className="swatches">{GENERIC_THREADS.map(t => <button key={t.hex} title={t.name + ' (generic)'} style={{ background: t.hex }} className={o.color === t.hex ? 'on' : ''} onClick={() => upd({ color: t.hex })} />)}</div>
        {!['running', 'triple', 'motif', 'manual', 'applique', 'radial'].includes(o.stitchType) && !(o.closed && (o.stitchType === 'satin' || o.stitchType === 'fishbone') && o.followShape !== false) && (
          <Row label={o.stitchType === 'fishbone' ? 'Vein angle' : 'Angle'} hint={o.stitchType === 'fishbone' ? 'Direction of the centre vein; stitches slant towards it from both sides' : 'Stitch direction (0° = horizontal, counter-clockwise positive)'}>
            <input type="range" min={0} max={179} step={1} value={Math.round(o.angle)} onChange={e => upd({ angle: +e.target.value }, 'angle')} />
            <Num value={o.angle} step={1} min={-360} max={360} digits={1} suffix="°" width={62} onCommit={v => upd({ angle: ((v % 180) + 180) % 180 })} />
          </Row>
        )}
        {!['running', 'triple', 'motif', 'manual'].includes(o.stitchType) && (
          <Row label="Spacing" hint="Stitch spacing (density) in mm between rows / satin stitches. Smaller = denser. ~0.4 mm typical; below 0.3 risks thread breaks">
            <input type="range" min={0.2} max={1.2} step={0.01} value={o.density} onChange={e => upd({ density: +e.target.value }, 'density')} />
            <Num value={o.density} step={0.01} min={0.15} max={3} suffix="mm" width={62} onCommit={v => upd({ density: v })} />
          </Row>
        )}
        {o.stitchType === 'radial' && (
          <Row label="Underlay"><select value={o.underlay === 'none' ? 'none' : 'edge'} onChange={e => upd({ underlay: e.target.value as Underlay })}><option value="none">None</option><option value="edge">Edge walk</option></select></Row>
        )}
        {(o.stitchType === 'satin' || o.stitchType === 'tatami' || o.stitchType === 'fishbone') && (
          <Row label="Underlay">
            <select value={o.underlay} onChange={e => upd({ underlay: e.target.value as Underlay })}>
              <option value="none">None</option><option value="center">Centre walk</option><option value="edge">Edge walk</option><option value="zigzag">Zigzag</option>
              <option value="tatami">Tatami underlay</option><option value="edge+zigzag">Edge walk + zigzag</option><option value="edge+tatami">Edge walk + tatami</option>
            </select>
          </Row>
        )}
        {['tatami', 'running', 'triple'].includes(o.stitchType) && <Row label="Stitch length" hint="Tatami: max stitch length. Running/triple: stitch length (shorter follows curves better).">
          <Num value={o.stitchLength} step={0.1} min={0.5} max={12} suffix="mm" onCommit={v => upd({ stitchLength: v })} />
        </Row>}
        {((isPath && ['satin', 'zigzag'].includes(o.stitchType)) || o.stitchType === 'zigzag' || o.stitchType === 'applique') && (
          <Row label={o.stitchType === 'applique' ? 'Cover width' : 'Column width'} hint="Width of the satin/zigzag column across the path"><Num value={o.strokeWidth} step={0.1} min={0.3} max={12} suffix="mm" onCommit={v => upd({ strokeWidth: v })} /></Row>
        )}
        {o.closed && o.stitchType === 'satin' && m.widthMm == null && stitches[o.id] && <Row label="Column width"><span className="muted">turning satin: follows the shape ({(() => { const b = bboxOfObjects([o]); return Math.min(b.w, b.h).toFixed(1) })()} mm across the bounding box)</span></Row>}
        {o.stitchType === 'motif' && (
          <>
            <Row label="Motif"><select value={o.motif || 'vine'} onChange={e => upd({ motif: e.target.value })}>{['vine', 'diamond', 'leaf', 'zigzag', 'loop'].map(x => <option key={x}>{x}</option>)}</select></Row>
            <Row label="Repeat length"><Num value={o.motifSize ?? 3} step={0.5} min={0.8} max={20} suffix="mm" onCommit={v => upd({ motifSize: v })} /></Row>
          </>
        )}
        {o.stitchType === 'manual' && <div className="muted small">Manual stitch: each node is one needle penetration ({o.points.length} points). Edit them with the Node tool.</div>}
        {o.stitchType === 'applique' && <div className="muted small">Applique sews: placement run → <b>stop</b> (place fabric) → tack-down → <b>stop</b> (trim fabric) → satin cover. Stops are written to DST/TBF/U01.</div>}
        {o.closed && (o.stitchType === 'satin' || o.stitchType === 'fishbone') && (
          <Row label="Turning" hint="Stitches turn with the shape: each stitch is perpendicular to the shape's curved centre line (like professional turning satin). Off = one fixed angle.">
            <label className="chk"><input type="checkbox" checked={o.followShape !== false} onChange={e => upd({ followShape: e.target.checked })} /> follow shape curve</label>
          </Row>
        )}
        {o.closed && (o.stitchType === 'satin' || o.stitchType === 'fishbone') && o.followShape !== false && <Row label="Split at" hint="Split satin: stitches longer than this are broken into staggered pieces (prevents snagging on wide shapes)"><Num value={o.satinSplit ?? 7} step={0.5} min={2} max={12} suffix="mm" onCommit={v => upd({ satinSplit: v })} /></Row>}
        {o.stitchType === 'radial' && (
          <>
            <Row label="Inner radius" hint="Where stitches stop towards the centre, as a fraction of the outer radius (used when the shape has no centre hole; with a hole they stop at the hole)."><Num value={o.radialInner ?? 0.22} step={0.02} min={0} max={0.8} digits={2} onCommit={v => upd({ radialInner: v })} /></Row>
            <Row label="Long-short" hint="Stagger the inner ends so needle holes don't pile up at the centre (like hand long-and-short work)."><label className="chk"><input type="checkbox" checked={o.longShort !== false} onChange={e => upd({ longShort: e.target.checked })} /> staggered inner ends</label></Row>
            <Row label="Split at" hint="Radial stitches longer than this are split into staggered pieces"><Num value={o.satinSplit ?? 7} step={0.5} min={2} max={12} suffix="mm" onCommit={v => upd({ satinSplit: v })} /></Row>
          </>
        )}
        {o.stitchType === 'fishbone' && <Row label="Slant" hint="How far the stitches lean towards the tip"><Num value={o.fishboneSlant ?? 35} step={5} min={0} max={70} digits={0} suffix="°" onCommit={v => upd({ fishboneSlant: v })} /></Row>}
        {['satin', 'fishbone', 'tatami', 'applique', 'radial'].includes(o.stitchType) && <Row label="Pull comp." hint="Satin: extends each stitch at both edges. Tatami: rows overshoot the outline by half this value. Offsets the fabric pulling stitches inwards."><Num value={o.pullComp} step={0.05} min={0} max={1} suffix="mm" onCommit={v => upd({ pullComp: v })} /></Row>}
        {!['manual', 'applique'].includes(o.stitchType) && (
          <Row label="Entry / exit" hint="Where this object starts and ends sewing. Set explicitly (filled markers) with the Reshape tool, or by 'Optimise sequence + auto start/end'. Hollow = generator default.">
            <span className="muted small">IN {fmtPt(o.entry ?? stitches[o.id]?.entry)}{o.entry ? '' : ' (auto)'} · OUT {fmtPt(o.exit ?? stitches[o.id]?.exit)}{o.exit ? '' : ' (auto)'}</span>
            <button className="mini" title="Edit on canvas" onClick={() => st.set({ tool: 'reshape' })}>pick</button>
            {(o.entry || o.exit) && <button className="mini" onClick={() => upd({ entry: null, exit: null })}>clear</button>}
          </Row>
        )}
        <Row label="Group">
          <span className="muted small">{o.group ? 'grouped (' + design.objects.filter(x => x.group === o.group).length + ')' : 'none'}</span>
          {objs.length > 1 && <button className="mini" onClick={() => st.group(ids)}>group</button>}
          {o.group && <button className="mini" onClick={() => st.ungroup(ids)}>ungroup</button>}
        </Row>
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
      <Section title="Digitizing intelligence" right={<Badge kind="rule-based" />}>
        {m.uncertain?.length > 0 && <div className="warn-box small">⚠ Needs review: {m.uncertain.join(' · ')}</div>}
        <div className="row"><button className="btn sm primary" onClick={() => st.autoParams(ids)} title="Re-derive stitch type, spacing, underlay, pull comp, length and angle from this object's geometry and the fabric">Auto parameters</button>
          <button className="btn sm" onClick={doRecommend}>Recommend for “{o.name}”</button>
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

const fmtPt = (p?: [number, number] | null) => (p ? `${p[0].toFixed(1)}, ${p[1].toFixed(1)}` : '—')

function Score({ label, v, sub }: { label: string; v: number | null | undefined; sub?: string }) {
  const c = v == null ? '#9ca3af' : v >= 80 ? '#16a34a' : v >= 60 ? '#ca8a04' : '#dc2626'
  return (
    <div className="score">
      <div className="sv" style={{ color: c }}>{v == null ? '—' : Math.round(v)}<small>/100</small></div>
      <div className="sl">{label}</div>{sub && <div className="tiny muted">{sub}</div>}
    </div>
  )
}

const zoomTo = (b: [number, number, number, number]) => {
  const pad = 4
  window.dispatchEvent(new CustomEvent('aes-zoombox', { detail: { x: b[0] - pad, y: b[1] - pad, w: b[2] - b[0] + 2 * pad, h: b[3] - b[1] + 2 * pad } }))
}

function SpotList({ label, spots, desc }: { label: string; spots: CheckSpot[]; desc: (s: CheckSpot) => string }) {
  if (!spots.length) return null
  return (
    <div className="small">{label}: {spots.map((s, i) => (
      <button key={i} className="mini" title={desc(s)} onClick={() => zoomTo(s.bboxMm)}>
        {s.color && <span className="sw" style={{ background: s.color }} />}{desc(s)}
      </button>
    ))}</div>
  )
}

/** Result of the pipeline's own check against the photo (run automatically after AI Digitize). */
function SelfCheckView({ sc }: { sc: SelfCheck }) {
  const [big, setBig] = useState(false)
  return (
    <div className="selfcheck">
      <div className="scores"><Score label="Self-check" v={sc.score}
        sub={`covers ${sc.coveragePct}% of the embroidery · ${sc.breakCount} possible line break(s)${sc.lineJoins ? ` · ${sc.lineJoins} broken line(s) re-joined` : ''}`} /></div>
      {sc.preview && <figure className={big ? 'evalimg' : undefined} onClick={() => setBig(!big)} style={{ cursor: 'zoom-in' }}>
        <img src={sc.preview} /><figcaption>red = not digitized · blue = stitches on bare fabric · yellow = 3+ fill layers · purple = possible break</figcaption></figure>}
      {sc.fixes.length > 0 && <div className="small">Fixed automatically: <ul className="tight">{sc.fixes.map((f, i) => <li key={i}>{f}</li>)}</ul></div>}
      <SpotList label="Not digitized" spots={sc.missed} desc={s => `${s.areaMm2} mm²`} />
      <SpotList label="Possible line breaks" spots={sc.breaks} desc={s => `${s.gapMm} mm gap`} />
      <SpotList label="Too thick (3+ layers)" spots={sc.thick} desc={s => `${s.areaMm2} mm²`} />
      <SpotList label="Stitches on bare fabric" spots={sc.extra} desc={s => `${s.areaMm2} mm²`} />
    </div>
  )
}

function EvaluationSection() {
  const { evaluation: ev, design } = useStore()
  const st = useStore.getState()
  return (
    <Section title="Evaluation" right={<Badge kind="rule-based" />}>
      <div className="muted tiny">Three separate measures. Visual similarity compares a rendering of the real stitches with the reference photo; it does not affect, and is not affected by, stitch quality or machine readiness.</div>
      <div className="row"><button className="btn sm primary" disabled={!design.objects.length} onClick={() => st.evaluate()}>{ev ? 'Re-evaluate' : 'Evaluate design'}</button></div>
      {ev && (
        <>
          <div className="scores">
            <Score label="Visual similarity" v={ev.visual?.score} sub={ev.visual ? `coverage ${ev.visual.coverageF1} · colour ${ev.visual.colour} · structure ${ev.visual.structure}` : 'needs a reference photo'} />
            <Score label="Stitch quality" v={ev.stitchQuality.score} sub={`${ev.stitchQuality.issueCounts.error || 0} err · ${ev.stitchQuality.issueCounts.warn || 0} warn · ${ev.stitchQuality.jumpsPer1000} jumps/1k`} />
            <Score label="Machine readiness" v={ev.machine.score} sub={ev.machine.ready ? 'ready (critical checks pass)' : 'NOT ready'} />
          </div>
          {ev.visual?.render && <figure className="evalimg"><img src={ev.visual.render} /><figcaption>stitches as rasterised for the comparison (precision {ev.visual.precision} · recall {ev.visual.recall})</figcaption></figure>}
          <table className="stats"><tbody>{ev.machine.items.map(i => <tr key={i.check}><td>{i.ok ? '✓' : i.critical ? '⛔' : '⚠'} {i.check}</td><td className="small">{i.detail}</td></tr>)}</tbody></table>
          <div className="muted tiny">{ev.visual?.note} {ev.machine.note}</div>
        </>
      )}
    </Section>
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
      <EvaluationSection />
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
            {a.selfCheck && <SelfCheckView sc={a.selfCheck} />}
            {a.regions && a.regions.length > 0 && (
              <div className="small">Embroidery areas: {a.regions.map((r, i) => <button key={i} className="mini" onClick={() => window.dispatchEvent(new CustomEvent('aes-zoombox', { detail: { x: r.bboxMm[0], y: r.bboxMm[1], w: r.bboxMm[2] - r.bboxMm[0], h: r.bboxMm[3] - r.bboxMm[1] } }))}>{r.label || 'region'} {i + 1}</button>)}
                <label className="chk"><input type="checkbox" checked={useStore.getState().show.regions} onChange={e => st.set({ show: { ...useStore.getState().show, regions: e.target.checked } })} /> show</label></div>
            )}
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
            <tr><td>Production time <em>(estimate)</em></td><td>≈ {stats.estMinutes} min / piece{stats.piecesPerHour ? ` · ≈ ${stats.piecesPerHour} pcs/h on ${stats.heads} head(s)` : ''}</td></tr>
            <tr><td>Stops (applique)</td><td>{stats.stops ?? 0}</td></tr>
            <tr><td>Needles used</td><td>{stats.needlesUsed ?? '—'} of {design.machine.needles}</td></tr>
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
        <Row label="Preset"><select value="" onChange={e => { const k = e.target.value; if (k) st.commit(d => ({ ...d, machine: { ...d.machine, ...MACHINE_PRESETS[k] } })) }}><option value="">choose…</option>{Object.keys(MACHINE_PRESETS).map(k => <option key={k}>{k}</option>)}</select></Row>
        <Row label="Heads" hint="Multi-head machines sew the same design on every head at once (affects pieces/hour only)"><Num value={m.heads ?? 1} step={1} min={1} max={56} digits={0} onCommit={v => setM({ heads: v })} /></Row>
        <Row label="Lock stitches"><label className="chk"><input type="checkbox" checked={m.tieIn !== false} onChange={e => setM({ tieIn: e.target.checked })} /> tie-in</label><label className="chk"><input type="checkbox" checked={m.tieOff !== false} onChange={e => setM({ tieOff: e.target.checked })} /> tie-off</label></Row>
        <Row label="Trims"><label className="chk"><input type="checkbox" checked={m.trimAtColorChange !== false} onChange={e => setM({ trimAtColorChange: e.target.checked })} /> at colour change</label></Row>
        <Row label="Trim jumps over" hint="Connections longer than this are trimmed instead of left as jump threads"><Num value={m.trimDistance} step={0.5} min={1} max={30} suffix="mm" onCommit={v => setM({ trimDistance: v })} /></Row>
        <Row label="Min stitch"><Num value={m.minStitchLength ?? 0.3} step={0.05} min={0.1} max={1.5} suffix="mm" onCommit={v => setM({ minStitchLength: v })} /></Row>
        <Row label="Name"><input value={m.name} onChange={e => setM({ name: e.target.value })} /></Row>
        <Row label="Manufacturer"><input value={m.manufacturer} onChange={e => setM({ manufacturer: e.target.value })} /></Row>
        <Row label="Hoop (W×H)"><Num value={m.hoopWidth} step={10} min={20} digits={0} suffix="mm" width={70} onCommit={v => setM({ hoopWidth: v })} /><Num value={m.hoopHeight} step={10} min={20} digits={0} suffix="mm" width={70} onCommit={v => setM({ hoopHeight: v })} /></Row>
        <Row label="Max design"><Num value={m.maxWidth} step={10} min={10} digits={0} suffix="mm" width={70} onCommit={v => setM({ maxWidth: v })} /><Num value={m.maxHeight} step={10} min={10} digits={0} suffix="mm" width={70} onCommit={v => setM({ maxHeight: v })} /></Row>
        <Row label="Needles"><Num value={m.needles} step={1} min={1} max={30} digits={0} onCommit={v => setM({ needles: v })} /></Row>
        <Row label="Output format"><select value={m.format} onChange={e => setM({ format: e.target.value })}>{['dst', 'tbf', 'u01', 'pes', 'exp', 'jef', 'vp3', 'svg'].map(f => <option key={f}>{f}</option>)}</select></Row>
        <Row label="Max stitch"><Num value={m.maxStitchLength} step={0.1} min={2} max={12.1} suffix="mm" onCommit={v => setM({ maxStitchLength: v })} /></Row>
        <Row label="Max stitches"><Num value={m.maxStitches} step={10000} min={1000} digits={0} onCommit={v => setM({ maxStitches: v })} /></Row>
        <Row label="Speed"><Num value={m.speedSpm} step={50} min={100} digits={0} suffix="spm" onCommit={v => setM({ speedSpm: v })} /></Row>
        <div className="muted tiny">Thread colours loaded on needles: use the Threads tab.</div>
      </Section>
    </>
  )
}
