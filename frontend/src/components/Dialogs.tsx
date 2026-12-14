import { useEffect, useRef, useState } from 'react'
import { api, DigitizeParams } from '../api'
import { useStore } from '../store'
import { Badge, Num, Row } from './ui'

function Modal({ title, onClose, children, wide }: { title: string; onClose: () => void; children: React.ReactNode; wide?: boolean }) {
  return (
    <div className="modal-bg" onMouseDown={e => e.target === e.currentTarget && onClose()}>
      <div className={'modal' + (wide ? ' wide' : '')}>
        <div className="modal-h">{title}<span className="spacer" /><button className="ic" onClick={onClose}>✕</button></div>
        <div className="modal-b">{children}</div>
      </div>
    </div>
  )
}

function fileToReference(file: File, widthMm: number): Promise<{ dataUrl: string; widthMm: number; heightMm: number }> {
  return new Promise((res, rej) => {
    const url = URL.createObjectURL(file)
    const im = new Image()
    im.onload = () => {
      const s = Math.min(1, 1100 / Math.max(im.naturalWidth, im.naturalHeight))
      const c = document.createElement('canvas')
      c.width = Math.round(im.naturalWidth * s); c.height = Math.round(im.naturalHeight * s)
      c.getContext('2d')!.drawImage(im, 0, 0, c.width, c.height)
      URL.revokeObjectURL(url)
      res({ dataUrl: c.toDataURL('image/jpeg', 0.88), widthMm, heightMm: (widthMm * c.height) / c.width })
    }
    im.onerror = () => rej(new Error('Cannot read this image'))
    im.src = url
  })
}

export function DigitizeDialog() {
  const st = useStore.getState()
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [p, setP] = useState<DigitizeParams>({ targetWidthMm: 150, maxColors: 10, minObjectMm2: 1, removeBackground: 'auto', detail: 0.6 })
  const [crop, setCrop] = useState<number[] | null>(null) // [x0, y0, x1, y1] as fractions of the image
  const dragStart = useRef<[number, number] | null>(null)
  const imgRef = useRef<HTMLImageElement>(null)
  const [err, setErr] = useState('')
  const close = () => st.set({ dialog: null })
  const pick = (f: File | null) => { setFile(f); setErr(''); setCrop(null); setPreview(f ? URL.createObjectURL(f) : null) }
  const run = async () => { close(); await st.digitize(file, { ...p, crop: crop || undefined, fabric: st.design.fabric }) }
  const frac = (e: React.PointerEvent): [number, number] => {
    const r = imgRef.current!.getBoundingClientRect()
    return [Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)), Math.max(0, Math.min(1, (e.clientY - r.top) / r.height))]
  }
  const onDown = (e: React.PointerEvent) => { if (!imgRef.current) return; (e.target as HTMLElement).setPointerCapture(e.pointerId); dragStart.current = frac(e); setCrop(null) }
  const onMove = (e: React.PointerEvent) => {
    if (!dragStart.current) return
    const [x0, y0] = dragStart.current, [x1, y1] = frac(e)
    setCrop([Math.min(x0, x1), Math.min(y0, y1), Math.max(x0, x1), Math.max(y0, y1)])
  }
  const onUp = () => { dragStart.current = null; if (crop && (crop[2] - crop[0] < 0.03 || crop[3] - crop[1] < 0.03)) setCrop(null) }
  const refOnly = async () => {
    if (!file) return
    try {
      const r = await fileToReference(file, p.targetWidthMm)
      st.commit(d => ({ ...d, reference: { ...r, opacity: 0.9 } }))
      st.set({ show: { ...st.show, reference: true } })
      st.notify('Reference image placed on the canvas. Press AI Digitize to generate objects.', 'ok')
      close()
    } catch (e: any) { setErr(e.message) }
  }
  return (
    <Modal title="Import reference & AI Digitize" onClose={close} wide>
      <div className="dlg-grid crop-grid">
        <div>
          <div className="drop" onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); pick(e.dataTransfer.files[0] || null) }}>
            {preview ? (
              <div className="cropwrap" onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp}>
                <img ref={imgRef} src={preview} draggable={false} />
                {crop && <div className="cropbox" style={{ left: `${crop[0] * 100}%`, top: `${crop[1] * 100}%`, width: `${(crop[2] - crop[0]) * 100}%`, height: `${(crop[3] - crop[1]) * 100}%` }} />}
              </div>
            ) : <span>Drop an image here (JPG/PNG: phone photo, WhatsApp image, scan)</span>}
          </div>
          <div className="row">
            <input type="file" accept="image/*" onChange={e => pick(e.target.files?.[0] || null)} />
            {crop && <button className="mini" onClick={() => setCrop(null)}>clear crop</button>}
          </div>
          {preview && <div className="muted tiny">{crop ? `Crop: ${Math.round((crop[2] - crop[0]) * 100)}% × ${Math.round((crop[3] - crop[1]) * 100)}% of the photo. Only this area is digitized.` : 'Tip: drag on the photo to select just the embroidery panel (e.g. the lotus motif). Cropping gives much more detail and avoids labels/folds.'}</div>}
        </div>
        <div>
          <Row label={crop ? 'Real width of crop' : 'Real width'} hint="Real-world width of the digitized area. All stitch rules use millimetres, so set this to the actual size."><Num value={p.targetWidthMm} step={5} min={10} max={600} digits={0} suffix="mm" onCommit={v => setP({ ...p, targetWidthMm: v })} /></Row>
          <div className="sizepresets">
            <span className="muted tiny">{crop ? 'Crop is' : 'Photo shows'}:</span>
            {([['Booti / motif', 60], ['Blouse back', 240], ['Kurti yoke', 260], ['Kurti front panel', 420], ['Dupatta corner', 180]] as [string, number][]).map(([l, v]) =>
              <button key={l} className={'mini' + (p.targetWidthMm === v ? ' on' : '')} title={`Set real width to ${v} mm (typical; measure your garment for exact size)`} onClick={() => setP({ ...p, targetWidthMm: v })}>{l} ~{v}</button>)}
          </div>
          <div className="muted tiny">Measure the real width with a tape if you can: a whole-garment photo shown at a small width makes every border and petal too thin, which merges them into flat blobs.</div>
          <Row label="Max colours"><Num value={p.maxColors} step={1} min={2} max={16} digits={0} onCommit={v => setP({ ...p, maxColors: v })} /></Row>
          <Row label="Detail" hint="Higher keeps more colour shades, thinner lines and smaller shapes"><input type="range" min={0} max={1} step={0.05} value={p.detail} onChange={e => setP({ ...p, detail: +e.target.value })} /><span className="muted">{Math.round(p.detail * 100)}%</span></Row>
          <Row label="Min. object"><Num value={p.minObjectMm2} step={0.5} min={0.2} max={100} suffix="mm²" onCommit={v => setP({ ...p, minObjectMm2: v })} /></Row>
          <Row label="AI elements" hint="Segment Anything (MobileSAM, runs on this computer): separates touching petals/leaves of one colour into their own objects. Adds ~10-25 s on a laptop CPU.">
            <label className="chk"><input type="checkbox" checked={p.useSam !== false} onChange={e => setP({ ...p, useSam: e.target.checked })} /> separate touching elements (SAM)</label></Row>
          <Row label="Background"><select value={p.removeBackground} onChange={e => setP({ ...p, removeBackground: e.target.value as any })}><option value="auto">Auto-remove fabric</option><option value="off">Keep whole image</option></select></Row>
          <div className="note small">
            Detail pipeline: fabric &amp; folds are removed, each petal/bud becomes its own <b>fishbone (leaf satin)</b> object, kantha outlines / stems / border rows become <b>centre-line running stitch</b> paths, sequins become dots.
          </div>
        </div>
      </div>
      <div className="warn-box">
        <b>What runs:</b> classical computer vision on the server (OpenCV: fabric colour model + texture test, mean-shift, k-means thread colours, line/body separation, skeleton tracing, contour vectorisation, rule-based labelling and stitch selection). <Badge kind="rule-based" /> No trained AI model is used; expect a strong first draft that a digitizer reviews and corrects.
      </div>
      {err && <div className="err">{err}</div>}
      <div className="row end">
        <button className="btn" onClick={() => { close(); st.digitize(null, { ...p, targetWidthMm: 100 }) }}>Use demo floral (synthetic)</button>
        <button className="btn" disabled={!file} onClick={refOnly}>Place reference only</button>
        <button className="btn primary" disabled={!file} onClick={run}>✦ Run AI Digitize{crop ? ' (crop)' : ''}</button>
      </div>
    </Modal>
  )
}

function download(name: string, mime: string, bytes: Uint8Array | string) {
  const blob = new Blob([bytes as any], { type: mime })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob); a.download = name; document.body.appendChild(a); a.click(); a.remove()
  setTimeout(() => URL.revokeObjectURL(a.href), 2000)
}

export function ExportDialog() {
  const st = useStore.getState()
  const { design, check } = useStore()
  const [formats, setFormats] = useState<Record<string, any>>({})
  const [fmt, setFmt] = useState(['dst', 'tbf', 'u01', 'pes', 'exp', 'jef', 'vp3', 'svg'].includes(design.machine.format) ? design.machine.format : 'dst')
  const [result, setResult] = useState<any>(null)
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const [includeStitches, setIncludeStitches] = useState(true)
  useEffect(() => { api.formats().then(setFormats).catch(e => setErr(e.message)) }, [])
  const errors = check?.issues.filter(i => i.severity === 'error').length || 0
  const info = formats[fmt]
  const go = async () => {
    setBusy(true); setErr(''); setResult(null)
    try {
      if (fmt === 'project') {
        download((design.name || 'design') + '.aesproj.json', 'application/json', JSON.stringify(st.projectJSON()))
        setResult({ project: true })
      } else {
        const r = await api.exportFile({ name: design.name, objects: design.objects, machine: design.machine }, fmt, includeStitches)
        const bin = atob(r.dataBase64)
        const bytes = new Uint8Array(bin.length)
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i)
        download(r.filename, r.mime, bytes)
        setResult(r)
      }
    } catch (e: any) { setErr(e.message) } finally { setBusy(false) }
  }
  const order = ['dst', 'tbf', 'u01', 'pes', 'exp', 'jef', 'vp3', 'worksheet', 'svg', 'emb', 'emd']
  return (
    <Modal title="Export design" onClose={() => st.set({ dialog: null })} wide>
      <div className="dlg-grid">
        <div className="fmtlist">
          {order.filter(f => formats[f]).map(f => (
            <label key={f} className={'fmt' + (fmt === f ? ' on' : '') + (formats[f].implemented ? '' : ' off')}>
              <input type="radio" name="fmt" checked={fmt === f} onChange={() => setFmt(f)} />
              <b>{formats[f].label}</b> {formats[f].implemented ? <span className="okchip">implemented</span> : <span className="noChip">not supported</span>}
            </label>
          ))}
          <label className={'fmt' + (fmt === 'project' ? ' on' : '')}><input type="radio" name="fmt" checked={fmt === 'project'} onChange={() => setFmt('project')} /><b>Project (.aesproj.json)</b> <span className="okchip">editable</span></label>
        </div>
        <div>
          {fmt === 'project' ? (
            <div className="note">Full editable project (objects, parameters, machine, embedded reference image). Re-open with <b>Open ▸ from file</b>. Only this app reads it.</div>
          ) : info ? (
            <>
              <div className={'note' + (info.implemented ? '' : ' bad')}>{info.note}</div>
              {info.implemented && <div className="muted small">Contains: {info.stitches ? 'stitches' : 'no stitches'} · {info.colors ? 'thread colours' : 'no thread colours'} · {info.objects ? 'editable vector objects' : 'no editable objects'}.</div>}
              {fmt === 'svg' && <label className="chk"><input type="checkbox" checked={includeStitches} onChange={e => setIncludeStitches(e.target.checked)} /> include stitch-preview layer</label>}
            </>
          ) : null}
          <div className="muted small pad">Opening in Wilcom EmbroideryStudio: <b>DST/TBF/U01</b> (or PES) open as stitch files; <b>SVG</b> carries the vector shapes. Native <b>EMB</b>/<b>EMD</b> cannot be generated (proprietary, no public specification): open the DST + SVG in EmbroideryStudio and <i>Save As .EMB</i> there. Not tested inside Wilcom by this app: please evaluate and report what you see.</div>
          {errors > 0 && <div className="warn-box">⚠ {errors} quality error(s) are present (e.g. hoop overflow or too many colours). Export still works; review the Quality panel.</div>}
        </div>
      </div>
      {err && <div className="err">{err}</div>}
      {result && !result.project && (
        <div className="note ok">
          <b>{result.filename}</b> · {result.bytes.toLocaleString()} bytes downloaded.
          {result.verification?.reread && (
            <div className="small">Verification (file re-read independently): {result.verification.ok ? '✓ matches design' : '⚠ mismatch'} — {Object.entries(result.verification.reread).filter(([k]) => k !== 'header').map(([k, v]) => `${k}: ${v}`).join(' · ')}</div>
          )}
          {result.verification?.reread?.header && <div className="muted tiny">DST header: {result.verification.reread.header}</div>}
          {result.verification?.decoder && <div className="muted tiny">Re-read with: {result.verification.decoder}{result.verification.note ? ' · ' + result.verification.note : ''}</div>}
          {result.verification?.needlePlan && <div className="small">Needle plan: {result.verification.needlePlan.map((b: any, i: number) => <span key={i} className="np"><i className="sw" style={{ background: b.color }} />N{b.needle}</span>)}</div>}
          <div className="muted tiny">Design: {result.stats.stitches.toLocaleString()} stitches, {result.stats.threadColors} colours, {result.stats.widthMm}×{result.stats.heightMm} mm.</div>
        </div>
      )}
      <div className="row end">
        <button className="btn" onClick={() => st.set({ dialog: null })}>Close</button>
        <button className="btn primary" disabled={busy || (fmt !== 'project' && !(info && info.implemented)) || !design.objects.length} onClick={go}>{busy ? 'Exporting…' : 'Export / download'}</button>
      </div>
    </Modal>
  )
}

export function OpenDialog() {
  const st = useStore.getState()
  const [list, setList] = useState<{ name: string; modified: number; bytes: number }[]>([])
  const [err, setErr] = useState('')
  const refresh = () => api.projects().then(setList).catch(e => setErr(e.message))
  useEffect(() => { refresh() }, [])
  const open = async (name: string) => { try { st.loadProject(await api.loadProject(name)); st.set({ dialog: null }); st.notify(`Opened "${name}"`, 'ok') } catch (e: any) { setErr(e.message) } }
  const fromFile = async (f: File | null) => {
    if (!f) return
    try { st.loadProject(JSON.parse(await f.text())); st.set({ dialog: null }); st.notify('Project loaded', 'ok') } catch (e: any) { setErr('Not a valid project file: ' + e.message) }
  }
  return (
    <Modal title="Open project" onClose={() => st.set({ dialog: null })}>
      <div className="muted small">Saved projects (stored in <code>data/projects/</code> next to the app):</div>
      <div className="projlist">
        {list.length === 0 && <div className="muted pad">No saved projects yet. Use Save in the toolbar.</div>}
        {list.map(p => (
          <div key={p.name} className="proj"><b onClick={() => open(p.name)}>{p.name}</b><span className="muted">{new Date(p.modified * 1000).toLocaleString()} · {(p.bytes / 1024).toFixed(0)} KB</span>
            <button className="mini" onClick={() => open(p.name)}>open</button>
            <button className="mini" onClick={async () => { if (confirm(`Delete "${p.name}"?`)) { await api.deleteProject(p.name); refresh() } }}>delete</button></div>
        ))}
      </div>
      <Row label="From file"><input type="file" accept=".json,application/json" onChange={e => fromFile(e.target.files?.[0] || null)} /></Row>
      {err && <div className="err">{err}</div>}
    </Modal>
  )
}
