import { useStore } from '../store'

export default function TopBar() {
  const { design, past, future, view, check, tool, sim, compare, dirty } = useStore()
  const st = useStore.getState()
  const stats = check?.stats
  const zoomBy = (k: number) => useStore.setState({ view: { ...view, zoom: Math.max(0.3, Math.min(60, view.zoom * k)) } })
  const save = async () => {
    try {
      const { api } = await import('../api')
      await api.saveProject(design.name || 'Untitled', st.projectJSON())
      useStore.setState({ dirty: false })
      st.notify(`Saved "${design.name}" to data/projects/`, 'ok')
    } catch (e: any) { st.notify('Save failed: ' + e.message, 'error') }
  }
  const newP = () => { if (!dirty || confirm('Discard unsaved changes and start a new project?')) st.newProject() }
  return (
    <div className="topbar">
      <div className="brand"><span className="logo">✦</span> Embroidery Studio</div>
      <div className="group">
        <button className="tb" onClick={newP} title="New project">▫ New</button>
        <button className="tb" onClick={() => st.set({ dialog: 'open' })} title="Open project">⌂ Open</button>
        <button className="tb" onClick={save} title="Save project (Ctrl+S)">▣ Save{dirty ? '*' : ''}</button>
      </div>
      <div className="group">
        <button className="tb" disabled={!past.length} onClick={st.undo} title="Undo (Ctrl+Z)">↶ Undo</button>
        <button className="tb" disabled={!future.length} onClick={st.redo} title="Redo (Ctrl+Y)">↷ Redo</button>
      </div>
      <div className="group">
        <button className="tb" onClick={() => st.set({ dialog: 'digitize' })} title="Import a reference image">⇪ Import image</button>
        <button className="tb accent" onClick={() => st.set({ dialog: 'digitize' })} title="Analyse the image and generate embroidery objects">✦ AI Digitize</button>
        <button className="tb" onClick={() => st.set({ dialog: 'export' })} title="Export DST / SVG / ...">⇩ Export</button>
      </div>
      <div className="group">
        <button className="tb sq" onClick={() => zoomBy(1 / 1.25)} title="Zoom out">−</button>
        <span className="zoomval">{Math.round((view.zoom / 3.78) * 100)}%</span>
        <button className="tb sq" onClick={() => zoomBy(1.25)} title="Zoom in">+</button>
        <button className="tb" onClick={() => window.dispatchEvent(new Event('aes-fit'))} title="Fit hoop in window">Fit</button>
      </div>
      <input className="nameinput" value={design.name} onChange={e => st.commit(d => ({ ...d, name: e.target.value }), 'name')} title="Design name" />
      <div className="spacer" />
      <div className="readout" title="Computed by the built-in stitch generator for the current objects">
        <span><b>{stats ? stats.widthMm.toFixed(1) : '—'}</b> × <b>{stats ? stats.heightMm.toFixed(1) : '—'}</b> mm</span>
        <span><b>{stats ? stats.stitches.toLocaleString() : '—'}</b> stitches</span>
        <span><b>{stats ? stats.threadColors : '—'}</b> colours</span>
      </div>
    </div>
  )
}
