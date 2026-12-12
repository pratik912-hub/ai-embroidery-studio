import { useEffect, useRef } from 'react'
import { buildStream } from '../sim'
import { useStore } from '../store'

export function ViewBar() {
  const { show, compare, sim, design, soloId } = useStore()
  const st = useStore.getState()
  const T = ({ k, label, title }: { k: keyof typeof show; label: string; title: string }) => (
    <button className={'vb' + (show[k] ? ' on' : '')} title={title} onClick={() => st.set({ show: { ...show, [k]: !show[k] } })}>{label}</button>
  )
  return (
    <div className="viewbar">
      <T k="reference" label="Reference" title="Show original reference image under the design (overlay mode)" />
      {design.reference && show.reference && compare === 'off' && (
        <input type="range" min={0.1} max={1} step={0.05} value={design.reference.opacity} title="Reference opacity" onChange={e => st.commit(d => ({ ...d, reference: d.reference ? { ...d.reference, opacity: +e.target.value } : null }), 'refop')} />
      )}
      <T k="vectors" label="Vectors" title="Show flat vector shapes of objects" />
      <T k="stitches" label="Stitches" title="Show generated stitch paths" />
      <T k="realistic" label="3D threads" title="Realistic thread rendering (each stitch drawn as a shaded thread, like TrueView). Off = thin stitch lines" />
      <T k="detection" label="Detected regions" title="Outline detected regions with category and confidence" />
      <T k="jumps" label="Jumps" title="Show jump / travel moves (red dashed)" />
      <T k="directions" label="Directions" title="Stitch direction indicators (fixed angle arrows; turning satin sampled from the real stitches)" />
      <T k="needles" label="Needle pts" title="Needle penetration points (visible when zoomed in)" />
      <T k="entryExit" label="In/Out" title="Entry (green) and exit (red) points of selected objects" />
      <T k="grid" label="Grid" title="Show grid" />
      <span className="vsep" />
      {(['off', 'wipe', 'side'] as const).map(c => (
        <button key={c} className={'vb' + (compare === c ? ' on' : '')} title={c === 'off' ? 'Single view' : c === 'wipe' ? 'Wipe compare: drag the divider' : 'Side by side: original | generated'} onClick={() => { if (c !== 'off' && !design.reference) return st.notify('No reference image to compare with.', 'error'); st.set({ compare: c }) }}>
          {c === 'off' ? 'Single' : c === 'wipe' ? 'Compare: wipe' : 'Compare: side'}
        </button>
      ))}
      <span className="vsep" />
      <button className={'vb' + (sim.on ? ' on' : '')} title="Stitch simulation" onClick={() => st.set({ sim: { ...sim, on: !sim.on, playing: false, pos: 0 } })}>▶ Simulate</button>
      {soloId && <button className="vb on" onClick={() => st.set({ soloId: null })}>Solo layer ✕</button>}
    </div>
  )
}

export function SimBar() {
  const { sim, design, stitches, show } = useStore()
  const st = useStore.getState()
  const stream = buildStream(design.objects, stitches)
  const n = stream.n
  const raf = useRef(0)
  const last = useRef(0)
  useEffect(() => {
    if (!sim.playing) return
    const tick = (t: number) => {
      const dt = last.current ? Math.min(t - last.current, 60) : 16
      last.current = t
      const s = useStore.getState().sim
      const pos = s.pos + (dt / 1000) * s.speed * Math.max(120, n / 12)
      if (pos >= n - 1) { useStore.setState({ sim: { ...s, pos: n - 1, playing: false } }); return }
      useStore.setState({ sim: { ...s, pos } })
      raf.current = requestAnimationFrame(tick)
    }
    last.current = 0
    raf.current = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf.current)
  }, [sim.playing, n])
  const i = Math.min(Math.floor(sim.pos), Math.max(n - 1, 0))
  const col = n ? stream.colors[stream.colorIdx[i]] : '#999'
  const cc = stream.colorChanges.filter(x => x <= i).length
  const jumps = Array.from({ length: i + 1 }).reduce<number>((a, _, k) => a + (stream.jump[k] ? 1 : 0), 0)
  const set = (p: Partial<typeof sim>) => useStore.setState({ sim: { ...sim, ...p } })
  return (
    <div className="simbar">
      <button className="btn sm" onClick={() => set({ playing: !sim.playing, pos: sim.pos >= n - 1 ? 0 : sim.pos })}>{sim.playing ? '❚❚ Pause' : '▶ Play'}</button>
      <button className="btn sm" onClick={() => set({ pos: 0, playing: false })}>⏮</button>
      <button className="btn sm" onClick={() => set({ pos: Math.max(0, i - 1), playing: false })}>◂ stitch</button>
      <button className="btn sm" onClick={() => set({ pos: Math.min(n - 1, i + 1), playing: false })}>stitch ▸</button>
      <input className="scrub" type="range" min={0} max={Math.max(n - 1, 0)} value={Math.min(sim.pos, Math.max(n - 1, 0))} onChange={e => set({ pos: +e.target.value, playing: false })} />
      <select value={sim.speed} onChange={e => set({ speed: +e.target.value })}>{[0.25, 0.5, 1, 2, 4, 8].map(s => <option key={s} value={s}>{s}×</option>)}</select>
      <span className="simtxt">stitch <b>{i + 1}</b> / {n} · colour {cc + 1}/{stream.colors.length ? stream.colorChanges.length + 1 : 0} <i className="sw" style={{ background: col }} /> · jumps so far {jumps}</span>
      <label className="chk"><input type="checkbox" checked={show.jumps} onChange={e => st.set({ show: { ...show, jumps: e.target.checked } })} /> show jumps</label>
    </div>
  )
}

export function StatusBar() {
  const { cursor, tool, selection, health, busy, design, check, view } = useStore()
  const issues = check?.issues || []
  const st = check?.stats
  const m = design.machine
  const nWarn = issues.filter(i => i.severity !== 'info').length
  return (
    <div className="statusbar">
      <span title="Total stitches (compiled stream, incl. underlay and lock stitches)">Stitches <b>{st ? st.stitches.toLocaleString() : '—'}</b></span>
      <span>Objects <b>{design.objects.length}</b>{selection.length ? ` (${selection.length} sel)` : ''}</span>
      <span title={st?.colors.join(' ')}>Colours <b>{st ? st.threadColors : '—'}</b>{st && <span className="sbsw">{st.colors.slice(0, 12).map(c => <i key={c} className="sw" style={{ background: c }} />)}</span>}</span>
      <span>Size <b>{st ? `${st.widthMm} × ${st.heightMm}` : '—'}</b> mm</span>
      <span title={st?.estimateNote}>Time ≈ <b>{st ? st.estMinutes : '—'}</b> min{st?.piecesPerHour ? ` · ${st.piecesPerHour} pcs/h` : ''} <em>(est.)</em></span>
      <span title="Machine profile (Machine menu)">Machine <b>{m.name}</b> · {m.needles}N × {m.heads ?? 1}H · {m.hoopWidth}×{m.hoopHeight}</span>
      <span>Zoom <b>{Math.round((view.zoom / 3.78) * 100)}%</b></span>
      <span className="spacer" />
      <span>{cursor ? `x ${cursor[0].toFixed(1)}  y ${cursor[1].toFixed(1)} mm` : 'x — y —'}</span>
      <span>Tool <b>{tool}</b></span>
      {nWarn > 0 && <span className={issues.some(i => i.severity === 'error') ? 'sb-err' : 'sb-warn'}>{nWarn} warning(s)</span>}
      <span className={health ? 'sb-ok' : 'sb-err'} title={health ? `Image analysis: ${health.imageAnalysis}; assistant: ${health.assistant}` : ''}>● {health ? 'backend online' : 'backend offline'}</span>
      {busy && <span className="sb-busy">{busy}</span>}
    </div>
  )
}
