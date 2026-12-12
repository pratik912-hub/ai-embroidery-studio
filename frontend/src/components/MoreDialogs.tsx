import { useStore } from '../store'
import { TOOLS } from './ToolBar'

function Shell({ title, children }: { title: string; children: React.ReactNode }) {
  const close = () => useStore.getState().set({ dialog: null })
  return (
    <div className="modal-bg" onMouseDown={e => { if (e.target === e.currentTarget) close() }}>
      <div className="modal">
        <div className="modal-h"><b>{title}</b><button className="ic" onClick={close}>✕</button></div>
        <div className="modal-b">{children}</div>
        <div className="row end"><button className="btn" onClick={close}>Close</button></div>
      </div>
    </div>
  )
}

export function ShortcutsDialog() {
  return (
    <Shell title="Keyboard shortcuts">
      <table className="stats"><tbody>
        {TOOLS.map(t => <tr key={t.id}><td><kbd>{t.key}</kbd></td><td>{t.label}</td></tr>)}
        {[['Ctrl+Z / Ctrl+Y', 'Undo / redo'], ['Ctrl+C / X / V', 'Copy / cut / paste'], ['Ctrl+D', 'Duplicate'], ['Ctrl+G / Ctrl+Shift+G', 'Group / ungroup'],
          ['Ctrl+A', 'Select all'], ['Ctrl+S', 'Save'], ['Delete', 'Delete selection'], ['Arrows (Shift)', 'Nudge 0.5 mm (5 mm)'], ['+ / − / F', 'Zoom in / out / fit'],
          ['Space + drag, middle mouse', 'Pan'], ['Enter / double-click', 'Finish digitizing'], ['Backspace', 'Remove last digitized point'], ['Esc', 'Cancel / deselect']].map(([k, l]) => <tr key={k}><td><kbd>{k}</kbd></td><td>{l}</td></tr>)}
      </tbody></table>
    </Shell>
  )
}

export function AboutDialog() {
  return (
    <Shell title="What is real, rule-based or estimated">
      <div className="small about">
        <p><b>Image analysis</b> is classical computer vision (OpenCV / scikit-image): fabric modelling, colour segmentation, thread-texture cues, line/region/dot separation, vectorisation. No trained neural network is used. Object names (petal, leaf…) are rule-based guesses with a confidence value.</p>
        <p><b>Stitch construction</b> (engine/autoparams.py) follows written digitizing rules: column width and shape decide satin / fishbone / tatami / run / triple run; spacing, underlay, pull compensation and stitch length come from width and the fabric profile. Anything a photo cannot show (thread direction, whether an area was satin or fill) is flagged <i>needs review</i>.</p>
        <p><b>Stitches are real generated needle positions</b>: turning satin, split satin, fishbone, tatami with edge-walk travel and pull compensation, running, triple run, zigzag, motif run, manual stitches, applique (placement / tack-down / cover with machine stops), underlays (centre, edge, zigzag, tatami and combinations), tie-in/tie-off lock stitches.</p>
        <p><b>Machine files</b>: DST, TBF (needle numbers), U01 (needle numbers), PES, EXP, JEF, VP3 are written by pyembroidery from the compiled stitch stream and verified by re-reading (DST with an independent decoder). They have not been sewn on a physical machine here. <b>EMB and EMD cannot be written</b> (proprietary, no public specification): open the DST + SVG in Wilcom EmbroideryStudio and save as EMB there.</p>
        <p><b>Estimates</b>: production time, pieces per hour, thread consumption, fabric profiles and machine presets are editable starting values, not measured.</p>
        <p><b>Evaluation</b>: visual similarity is an automatic comparison of rendered stitches against the photo (coverage, colour, structure); stitch quality and machine readiness are rule-based checks. They are proxies, not a professional's judgement.</p>
      </div>
    </Shell>
  )
}

export function MachineDialog() {
  const { design } = useStore()
  const st = useStore.getState()
  const m = design.machine
  const set = (p: Partial<typeof m>) => st.commit(d => ({ ...d, machine: { ...d.machine, ...p } }), 'machine')
  const num = (label: string, k: keyof typeof m, step = 1, unit = '') => (
    <tr><td>{label}</td><td><input type="number" step={step} value={(m[k] as number) ?? ''} onChange={e => set({ [k]: +e.target.value } as any)} /> {unit}</td></tr>
  )
  return (
    <Shell title="Machine settings">
      <div className="muted tiny">Generic, editable profile. Nothing here claims compatibility with a specific machine model; check your machine manual.</div>
      <table className="stats"><tbody>
        <tr><td>Name</td><td><input value={m.name} onChange={e => set({ name: e.target.value })} /></td></tr>
        <tr><td>Manufacturer</td><td><input value={m.manufacturer} onChange={e => set({ manufacturer: e.target.value })} /></td></tr>
        {num('Heads', 'heads')}{num('Needles', 'needles')}
        {num('Hoop width', 'hoopWidth', 10, 'mm')}{num('Hoop height', 'hoopHeight', 10, 'mm')}
        {num('Max design width', 'maxWidth', 10, 'mm')}{num('Max design height', 'maxHeight', 10, 'mm')}
        {num('Max stitch length', 'maxStitchLength', 0.1, 'mm')}{num('Min stitch length', 'minStitchLength', 0.05, 'mm')}
        {num('Trim connections over', 'trimDistance', 0.5, 'mm')}{num('Speed', 'speedSpm', 50, 'spm')}
        {num('Max stitches', 'maxStitches', 10000)}{num('Max jumps', 'maxJumps', 10)}{num('Max trims', 'maxTrims', 10)}
        <tr><td>Output format</td><td><select value={m.format} onChange={e => set({ format: e.target.value })}>{['dst', 'tbf', 'u01', 'pes', 'exp', 'jef', 'vp3'].map(f => <option key={f}>{f}</option>)}</select></td></tr>
        <tr><td>Lock stitches</td><td><label className="chk"><input type="checkbox" checked={m.tieIn !== false} onChange={e => set({ tieIn: e.target.checked })} /> tie-in</label> <label className="chk"><input type="checkbox" checked={m.tieOff !== false} onChange={e => set({ tieOff: e.target.checked })} /> tie-off</label></td></tr>
        <tr><td>Trim at colour change</td><td><input type="checkbox" checked={m.trimAtColorChange !== false} onChange={e => set({ trimAtColorChange: e.target.checked })} /></td></tr>
      </tbody></table>
    </Shell>
  )
}
