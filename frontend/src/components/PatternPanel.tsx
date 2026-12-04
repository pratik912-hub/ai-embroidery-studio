import { useState } from 'react'
import { bboxOfObjects, IDENT, newId, Xf, xfObject } from '../geometry'
import { useStore } from '../store'
import { EmbObject, Pt } from '../types'
import { Num, Row, Section } from './ui'

type Mode = 'linear' | 'grid' | 'circular' | 'path' | 'border' | 'mirror'

export default function PatternPanel() {
  const { design, selection } = useStore()
  const st = useStore.getState()
  const [mode, setMode] = useState<Mode>('linear')
  const [p, setP] = useState({ count: 5, dx: 25, dy: 0, cols: 3, rows: 3, cx: 0, cy: 0, around: 'design', rotate: true, spacing: 18, margin: 12, alt: false, guide: '', axis: 'h', removeGuide: false, offset: 0 })
  const up = (o: Partial<typeof p>) => setP(x => ({ ...x, ...o }))
  const openPaths = design.objects.filter(o => !o.closed)
  const motifs = design.objects.filter(o => selection.includes(o.id) && o.id !== p.guide)
  const bb = motifs.length ? bboxOfObjects(motifs) : null

  const copyWith = (xfs: Xf[]) => {
    const out: EmbObject[] = []
    xfs.forEach((xf, k) => motifs.forEach(o => { const n = xfObject(o, xf); out.push({ ...n, id: newId(), name: `${o.name} ${k + 2}`, locked: false, meta: { ...(o.meta || {}), source: 'manual', pattern: mode } }) }))
    return out
  }
  const pathPoints = (guide: EmbObject): Pt[] => (guide.closed ? [...guide.points, guide.points[0]] : guide.points)
  const alongPath = (pts: Pt[], n: number, closed: boolean): Xf[] => {
    const cum = [0]
    for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    const total = cum[cum.length - 1]
    const xfs: Xf[] = []
    for (let k = 0; k < n; k++) {
      const s = closed ? (total * k) / n : n > 1 ? (total * k) / (n - 1) : 0
      let i = 1
      while (i < cum.length - 1 && cum[i] < s) i++
      const t = (s - cum[i - 1]) / Math.max(cum[i] - cum[i - 1], 1e-9)
      const a = pts[i - 1], b = pts[i]
      const x = a[0] + (b[0] - a[0]) * t, y = a[1] + (b[1] - a[1]) * t
      const ang = (Math.atan2(b[1] - a[1], b[0] - a[0]) * 180) / Math.PI
      xfs.push({ ox: bb!.cx, oy: bb!.cy, sx: p.alt && k % 2 ? -1 : 1, sy: 1, rot: p.rotate ? ang : 0, dx: x - bb!.cx, dy: y - bb!.cy })
    }
    return xfs
  }

  const apply = () => {
    if (!motifs.length || !bb) return st.notify('Select the motif object(s) first.', 'error')
    let xfs: Xf[] = []
    let removeIds: string[] = []
    if (mode === 'linear') for (let i = 1; i < p.count; i++) xfs.push({ ...IDENT(), dx: p.dx * i, dy: p.dy * i })
    else if (mode === 'grid') { for (let r = 0; r < p.rows; r++) for (let c = 0; c < p.cols; c++) if (r || c) xfs.push({ ...IDENT(), dx: p.dx * c, dy: p.dy * r }) }
    else if (mode === 'circular') {
      const all = bboxOfObjects(design.objects)
      const c: Pt = p.around === 'design' ? [all.cx, all.cy] : p.around === 'selection' ? [bb.cx, bb.cy] : [p.cx, p.cy]
      for (let i = 1; i < p.count; i++) {
        const a = (360 / p.count) * i
        xfs.push({ ...IDENT(c[0], c[1]), rot: a })
      }
      if (!p.rotate) xfs = xfs.map(x => { const r = (x.rot * Math.PI) / 180; const dx = c[0] + (bb.cx - c[0]) * Math.cos(r) - (bb.cy - c[1]) * Math.sin(r) - bb.cx; const dy = c[1] + (bb.cx - c[0]) * Math.sin(r) + (bb.cy - c[1]) * Math.cos(r) - bb.cy; return { ...IDENT(), dx, dy } })
    } else if (mode === 'path') {
      const g = design.objects.find(o => o.id === p.guide)
      if (!g) return st.notify('Pick a guide path (draw one with the Path tool first).', 'error')
      xfs = alongPath(pathPoints(g), p.count, g.closed).slice(0)
      if (p.removeGuide) removeIds = [g.id]
    } else if (mode === 'border') {
      const others = design.objects.filter(o => !selection.includes(o.id) && o.id !== p.guide)
      const base = bboxOfObjects(others.length ? others : motifs)
      const m = p.margin
      const rect: Pt[] = [[base.x - m, base.y - m], [base.x + base.w + m, base.y - m], [base.x + base.w + m, base.y + base.h + m], [base.x - m, base.y + base.h + m], [base.x - m, base.y - m]]
      const per = 2 * ((base.w + 2 * m) + (base.h + 2 * m))
      const n = Math.max(4, Math.round(per / Math.max(p.spacing, 2)))
      xfs = alongPath(rect, n, true)
    } else if (mode === 'mirror') {
      const all = bboxOfObjects(design.objects)
      const c: Pt = p.around === 'design' ? [all.cx, all.cy] : p.around === 'selection' ? [bb.cx, bb.cy] : [p.cx, p.cy]
      const mk = (sx: number, sy: number): Xf => ({ ox: c[0], oy: c[1], sx, sy, rot: 0, dx: 0, dy: 0 })
      if (p.axis === 'h') xfs = [mk(-1, 1)]
      else if (p.axis === 'v') xfs = [mk(1, -1)]
      else xfs = [mk(-1, 1), mk(1, -1), mk(-1, -1)]
    }
    if (!xfs.length) return st.notify('Nothing to create with these parameters.', 'error')
    const copies = copyWith(xfs)
    if (copies.length > 600) return st.notify('Too many objects (' + copies.length + '). Reduce the count.', 'error')
    st.addObjects(copies, false)
    if (removeIds.length) st.deleteObjects(removeIds)
    st.set({ selection: [...motifs.map(m => m.id), ...copies.map(c => c.id)] })
    st.notify(`Created ${copies.length} object(s).`, 'ok')
  }

  const showC = (mode === 'circular' || mode === 'mirror')
  return (
    <div className="inspector">
      <Section title="Repeat / symmetry / border">
        <div className="muted small">Select a motif on the canvas, choose a mode, press Create. Copies are real editable objects (undoable).</div>
        <div className="chips">{(['linear', 'grid', 'circular', 'path', 'border', 'mirror'] as Mode[]).map(m => <button key={m} className={'chip' + (mode === m ? ' on' : '')} onClick={() => setMode(m)}>{({ linear: 'Linear', grid: 'Grid', circular: 'Circular', path: 'Along path', border: 'Border', mirror: 'Mirror' })[m]}</button>)}</div>
        {(mode === 'linear' || mode === 'circular' || mode === 'path') && <Row label="Count (total)"><Num value={p.count} digits={0} step={1} min={2} max={200} onCommit={v => up({ count: v })} /></Row>}
        {mode === 'grid' && <><Row label="Columns"><Num value={p.cols} digits={0} step={1} min={1} max={30} onCommit={v => up({ cols: v })} /></Row><Row label="Rows"><Num value={p.rows} digits={0} step={1} min={1} max={30} onCommit={v => up({ rows: v })} /></Row></>}
        {(mode === 'linear' || mode === 'grid') && <><Row label="Step X"><Num value={p.dx} step={1} suffix="mm" onCommit={v => up({ dx: v })} /></Row><Row label="Step Y"><Num value={p.dy} step={1} suffix="mm" onCommit={v => up({ dy: v })} /></Row></>}
        {showC && (
          <Row label="Around">
            <select value={p.around} onChange={e => up({ around: e.target.value })}><option value="design">design centre</option><option value="selection">selection centre</option><option value="custom">custom point</option></select>
          </Row>
        )}
        {showC && p.around === 'custom' && <Row label="Point"><Num value={p.cx} step={1} suffix="x" width={64} onCommit={v => up({ cx: v })} /><Num value={p.cy} step={1} suffix="y" width={64} onCommit={v => up({ cy: v })} /></Row>}
        {mode === 'mirror' && <Row label="Axis"><select value={p.axis} onChange={e => up({ axis: e.target.value })}><option value="h">Horizontal flip (left↔right)</option><option value="v">Vertical flip (top↔bottom)</option><option value="both">Both (4-way)</option></select></Row>}
        {mode === 'path' && (
          <Row label="Guide path">
            <select value={p.guide} onChange={e => up({ guide: e.target.value })}><option value="">— choose —</option>{design.objects.filter(o => !o.closed || true).map(o => <option key={o.id} value={o.id}>{o.name}{o.closed ? ' (closed)' : ''}</option>)}</select>
          </Row>
        )}
        {mode === 'path' && openPaths.length === 0 && <div className="muted tiny">Tip: draw a guide with the Path tool; closed shapes also work as guides.</div>}
        {mode === 'path' && <label className="chk"><input type="checkbox" checked={p.removeGuide} onChange={e => up({ removeGuide: e.target.checked })} /> delete guide afterwards</label>}
        {mode === 'border' && <><Row label="Spacing"><Num value={p.spacing} step={1} min={3} suffix="mm" onCommit={v => up({ spacing: v })} /></Row><Row label="Margin"><Num value={p.margin} step={1} suffix="mm" onCommit={v => up({ margin: v })} /></Row><div className="muted tiny">Repeats the selected motif in a rectangle around all other objects.</div></>}
        {(mode === 'circular' || mode === 'path' || mode === 'border') && <label className="chk"><input type="checkbox" checked={p.rotate} onChange={e => up({ rotate: e.target.checked })} /> rotate copies to follow the {mode === 'circular' ? 'circle' : 'path'}</label>}
        {(mode === 'path' || mode === 'border') && <label className="chk"><input type="checkbox" checked={p.alt} onChange={e => up({ alt: e.target.checked })} /> alternate mirrored copies</label>}
        <div className="row pad"><button className="btn primary" onClick={apply} disabled={!motifs.length}>Create from {motifs.length} selected</button></div>
      </Section>
    </div>
  )
}
