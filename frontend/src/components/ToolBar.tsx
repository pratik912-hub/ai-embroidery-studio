import { TEMPLATES } from '../geometry'
import { useStore } from '../store'
import { Tool } from '../types'

const TOOLS: { id: Tool; icon: string; label: string; key: string }[] = [
  { id: 'select', icon: '➤', label: 'Selection', key: 'V' },
  { id: 'move', icon: '✥', label: 'Move', key: 'M' },
  { id: 'rotate', icon: '⟳', label: 'Rotate', key: 'R' },
  { id: 'resize', icon: '⤢', label: 'Resize', key: 'S' },
  { id: 'pan', icon: '✋', label: 'Pan (or hold Space / middle mouse)', key: 'H' },
  { id: 'shape', icon: '◧', label: 'Draw shape (rectangle / ellipse / polygon)', key: 'D' },
  { id: 'path', icon: '〰', label: 'Create path (open line / satin column)', key: 'P' },
  { id: 'add', icon: '❀', label: 'Add object from shape library', key: 'A' },
  { id: 'digitize', icon: '✎', label: 'Manual digitizing (click points)', key: 'G' },
]

export default function ToolBar() {
  const { tool, shapeMode, digitizeMode, digitizeSmooth, pathStitch, template } = useStore()
  const st = useStore.getState()
  return (
    <div className="toolcol">
      {TOOLS.map(t => (
        <button key={t.id} className={'tool' + (tool === t.id ? ' on' : '')} title={`${t.label} [${t.key}]`} onClick={() => st.set({ tool: t.id })}>{t.icon}</button>
      ))}
      <div className="tool-options">
        {tool === 'shape' && (
          <>
            <b>Shape</b>
            {(['rect', 'ellipse', 'polygon'] as const).map(m => <button key={m} className={'chip' + (shapeMode === m ? ' on' : '')} onClick={() => st.set({ shapeMode: m })}>{m}</button>)}
          </>
        )}
        {tool === 'path' && (
          <>
            <b>Path stitch</b>
            {(['satin', 'running', 'zigzag'] as const).map(m => <button key={m} className={'chip' + (pathStitch === m ? ' on' : '')} onClick={() => st.set({ pathStitch: m })}>{m}</button>)}
          </>
        )}
        {tool === 'digitize' && (
          <>
            <b>Digitize as</b>
            {([['fill', 'Fill'], ['column', 'Satin column'], ['run', 'Run line']] as const).map(([m, l]) => <button key={m} className={'chip' + (digitizeMode === m ? ' on' : '')} onClick={() => st.set({ digitizeMode: m })}>{l}</button>)}
            <label className="chk"><input type="checkbox" checked={digitizeSmooth} onChange={e => st.set({ digitizeSmooth: e.target.checked })} /> Smooth curve</label>
          </>
        )}
        {tool === 'add' && (
          <>
            <b>Shape library</b>
            {Object.keys(TEMPLATES).map(m => <button key={m} className={'chip' + (template === m ? ' on' : '')} onClick={() => st.set({ template: m })}>{m}</button>)}
            <small>Click the canvas to place.</small>
          </>
        )}
      </div>
    </div>
  )
}
