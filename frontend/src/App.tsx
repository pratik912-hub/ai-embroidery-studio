import { useEffect } from 'react'
import { api } from './api'
import { sortedObjects, useStore } from './store'
import { bboxOfObjects } from './geometry'
import AssistantPanel from './components/AssistantPanel'
import { StatusBar, SimBar, ViewBar } from './components/Bars'
import CanvasView from './components/CanvasView'
import { DigitizeDialog, ExportDialog, OpenDialog } from './components/Dialogs'
import Inspector from './components/Inspector'
import LayerList from './components/LayerList'
import PatternPanel from './components/PatternPanel'
import ThreadsPanel from './components/ThreadsPanel'
import ToolBar, { KEYTOOL } from './components/ToolBar'
import TopBar from './components/TopBar'
import MenuBar, { saveProject } from './components/MenuBar'
import SequencePanel from './components/SequencePanel'
import { AboutDialog, MachineDialog, ShortcutsDialog } from './components/MoreDialogs'
const AUTOSAVE = 'aes.autosave.v1'

export default function App() {
  const objects = useStore(s => s.design.objects)
  const dialog = useStore(s => s.dialog)
  const rightTab = useStore(s => s.rightTab)
  const toast = useStore(s => s.toast)
  const busy = useStore(s => s.busy)
  const simOn = useStore(s => s.sim.on)

  // health + restore autosave
  useEffect(() => {
    api.health().then(h => useStore.setState({ health: h })).catch(() => useStore.setState({ health: null }))
    try {
      const raw = localStorage.getItem(AUTOSAVE)
      if (raw) { const p = JSON.parse(raw); if (p?.design?.objects?.length) { useStore.getState().loadProject(p); useStore.getState().notify('Restored your last session (autosave).') } }
    } catch { /* ignore */ }
  }, [])

  // keep stitches in sync with objects (debounced: node dragging commits on every mouse move)
  useEffect(() => { const t = setTimeout(() => useStore.getState().syncStitches(), 90); return () => clearTimeout(t) }, [objects])
  useEffect(() => { api.fabrics().then(f => useStore.setState({ fabrics: f })).catch(() => {}) }, [])
  const machine = useStore(s => s.design.machine)
  useEffect(() => { useStore.getState().runCheck() }, [machine])

  // autosave (debounced)
  const design = useStore(s => s.design)
  useEffect(() => {
    const t = setTimeout(() => { try { localStorage.setItem(AUTOSAVE, JSON.stringify(useStore.getState().projectJSON())) } catch { /* quota */ } }, 1200)
    return () => clearTimeout(t)
  }, [design])

  // keyboard shortcuts
  useEffect(() => {
    const kd = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement
      if (t && ['INPUT', 'TEXTAREA', 'SELECT'].includes(t.tagName)) return
      const st = useStore.getState()
      const mod = e.ctrlKey || e.metaKey
      if (mod && e.key.toLowerCase() === 'z') { e.preventDefault(); e.shiftKey ? st.redo() : st.undo(); return }
      if (mod && e.key.toLowerCase() === 'y') { e.preventDefault(); st.redo(); return }
      if (mod && e.key.toLowerCase() === 'd') { e.preventDefault(); if (st.selection.length) st.duplicate(st.selection); return }
      if (mod && e.key.toLowerCase() === 'a') { e.preventDefault(); st.select(st.design.objects.map(o => o.id)); return }
      if (mod && e.key.toLowerCase() === 's') { e.preventDefault(); saveProject(); return }
      if (mod && e.key.toLowerCase() === 'c') { e.preventDefault(); st.copy(); return }
      if (mod && e.key.toLowerCase() === 'x') { e.preventDefault(); st.copy(true); return }
      if (mod && e.key.toLowerCase() === 'v') { e.preventDefault(); st.paste(); return }
      if (mod && e.key.toLowerCase() === 'g') { e.preventDefault(); e.shiftKey ? st.ungroup(st.selection) : st.group(st.selection); return }
      if (mod) return
      if (e.key === '+' || e.key === '=') { st.set({ view: { ...st.view, zoom: Math.min(200, st.view.zoom * 1.25) } }); return }
      if (e.key === '-') { st.set({ view: { ...st.view, zoom: Math.max(0.3, st.view.zoom / 1.25) } }); return }
      if (e.key.toLowerCase() === 'f' && !e.altKey) { window.dispatchEvent(new Event('aes-fit')); return }
      if (e.key === 'Delete' || e.key === 'Backspace') { if (st.selection.length) { e.preventDefault(); st.deleteObjects(st.selection) } return }
      if (e.key === 'Escape') { st.select([]); st.set({ tool: 'select' }); return }
      if (e.key.startsWith('Arrow') && st.selection.length) {
        e.preventDefault()
        const d = e.shiftKey ? 5 : 0.5
        const dx = e.key === 'ArrowLeft' ? -d : e.key === 'ArrowRight' ? d : 0, dy = e.key === 'ArrowUp' ? -d : e.key === 'ArrowDown' ? d : 0
        st.transform(st.selection, { ox: 0, oy: 0, sx: 1, sy: 1, rot: 0, dx, dy })
        return
      }
      const k = KEYTOOL[e.key.toLowerCase()]
      if (k && !e.altKey) st.set({ tool: k })
    }
    window.addEventListener('keydown', kd)
    return () => window.removeEventListener('keydown', kd)
  }, [])

  return (
    <div className="app">
      <MenuBar />
      <TopBar />
      <div className="main">
        <div className="left">
          <ToolBar />
          <LayerList />
        </div>
        <div className="center">
          <ViewBar />
          <CanvasView />
          {simOn && <SimBar />}
        </div>
        <div className="right">
          <div className="tabs">
            {([['inspector', 'Properties'], ['sequence', 'Sequence'], ['assistant', 'Assistant'], ['pattern', 'Pattern'], ['threads', 'Threads & fabric']] as const).map(([k, l]) => (
              <button key={k} className={rightTab === k ? 'on' : ''} onClick={() => useStore.setState({ rightTab: k })}>{l}</button>
            ))}
          </div>
          <div className="tabbody">
            {rightTab === 'inspector' && <Inspector />}
            {rightTab === 'sequence' && <SequencePanel />}
            {rightTab === 'assistant' && <AssistantPanel />}
            {rightTab === 'pattern' && <PatternPanel />}
            {rightTab === 'threads' && <ThreadsPanel />}
          </div>
        </div>
      </div>
      <StatusBar />
      {dialog === 'digitize' && <DigitizeDialog />}
      {dialog === 'export' && <ExportDialog />}
      {dialog === 'open' && <OpenDialog />}
      {dialog === 'machine' && <MachineDialog />}
      {dialog === 'shortcuts' && <ShortcutsDialog />}
      {dialog === 'about' && <AboutDialog />}
      {busy && <div className="busy"><div className="spinner" />{busy}</div>}
      {toast && <div className={'toast ' + toast.kind}>{toast.msg}</div>}
    </div>
  )
}
