import { TEMPLATES } from '../geometry'
import { useStore } from '../store'
import { Tool } from '../types'

export const TOOLS: { id: Tool; icon: string; label: string; key: string; group: string; hint: string }[] = [
  { id: 'select', icon: '➤', label: 'Select', key: 'V', group: 'Edit', hint: 'Click / drag-box to select. Drag to move; handles resize and rotate. Shift adds to the selection.' },
  { id: 'reshape', icon: '◇', label: 'Reshape', key: 'N', group: 'Edit', hint: 'Drag outline nodes, the green ENTRY / red EXIT points and the stitch-angle handle of the selected object.' },
  { id: 'nodes', icon: '⋄', label: 'Node editing', key: 'E', group: 'Edit', hint: 'Click an edge to insert a node; Alt+click or right-click a node to delete it; drag nodes to move them.' },
  { id: 'freehand', icon: '✎', label: 'Freehand digitizing', key: 'B', group: 'Digitize', hint: 'Press and drag. Ending near the start makes a closed fill; otherwise a running line.' },
  { id: 'magic', icon: '✨', label: 'AI click (SAM)', key: 'W', group: 'Digitize', hint: 'Click an element on the photo: AI outlines it. Tab = bigger/smaller, Shift+click adds a part, Alt+click removes a part, Enter adds it as an object (colour from the photo, stitch type auto).' },
  { id: 'outline', icon: '◯', label: 'Outline digitizing', key: 'O', group: 'Digitize', hint: 'Click points around a shape; it is stitched as an outline (running or triple run). Enter / double-click to finish.' },
  { id: 'satin', icon: '▥', label: 'Satin column', key: 'C', group: 'Digitize', hint: 'Click points along the centre of a column; width is set in the options. Enter / double-click to finish.' },
  { id: 'tatami', icon: '▦', label: 'Tatami fill', key: 'T', group: 'Digitize', hint: 'Click the boundary of an area (closes automatically). Enter / double-click / click the first point to finish.' },
  { id: 'running', icon: '⋯', label: 'Running stitch', key: 'R', group: 'Digitize', hint: 'Click points of an open line stitched as a running stitch.' },
  { id: 'manual', icon: '⁘', label: 'Manual stitch', key: 'M', group: 'Digitize', hint: 'Every click is one needle penetration (exact stitch placement).' },
  { id: 'motif', icon: '❦', label: 'Motif run', key: 'I', group: 'Digitize', hint: 'Click a path; a small stitched motif is repeated along it (choose the motif in the options).' },
  { id: 'applique', icon: '▣', label: 'Applique', key: 'A', group: 'Digitize', hint: 'Click the boundary of the applique fabric: placement run → stop → tack-down → stop → satin cover.' },
  { id: 'branch', icon: '⑂', label: 'Branching', key: 'Y', group: 'Object', hint: 'Select 2+ objects, then click where stitching should start: they are sequenced nearest-first with chained entry/exit points and grouped.' },
  { id: 'knife', icon: '✂', label: 'Split object (knife)', key: 'X', group: 'Object', hint: 'Select one closed object, then drag a cutting line across it.' },
  { id: 'measure', icon: '📏', label: 'Measure', key: 'Q', group: 'View', hint: 'Drag to measure distance (mm) and angle.' },
  { id: 'zoom', icon: '🔍', label: 'Zoom', key: 'Z', group: 'View', hint: 'Click to zoom in, Alt/right-click to zoom out, drag a box to zoom to it. Wheel zooms everywhere.' },
  { id: 'pan', icon: '✋', label: 'Pan', key: 'H', group: 'View', hint: 'Drag to pan (or hold Space / middle mouse in any tool).' },
  { id: 'shape', icon: '◧', label: 'Draw shape', key: 'D', group: 'Extra', hint: 'Rectangle / ellipse / polygon as a filled object.' },
  { id: 'add', icon: '❀', label: 'Shape library', key: 'L', group: 'Extra', hint: 'Click the canvas to place a library shape.' },
]
export const KEYTOOL: Record<string, Tool> = Object.fromEntries(TOOLS.map(t => [t.key.toLowerCase(), t.id]))
export const MOTIFS = ['vine', 'diamond', 'leaf', 'zigzag', 'loop']

export default function ToolBar() {
  const { tool, shapeMode, template, motifName, motifSize, columnWidth, outlineStitch, selection, magic, magicMode } = useStore()
  const st = useStore.getState()
  const cur = TOOLS.find(t => t.id === tool)
  let lastGroup = ''
  return (
    <div className="toolcol">
      <div className="toolgrid">
        {TOOLS.map(t => {
          const sep = t.group !== lastGroup
          lastGroup = t.group
          return (
            <span key={t.id} className="toolwrap">
              {sep && <span className="toolgroup">{t.group}</span>}
              <button className={'tool' + (tool === t.id ? ' on' : '')} title={`${t.label} [${t.key}]\n${t.hint}`} onClick={() => st.set({ tool: t.id })}>{t.icon}</button>
            </span>
          )
        })}
      </div>
      <div className="tool-options">
        {cur && <><b>{cur.label}</b><small>{cur.hint}</small></>}
        {tool === 'shape' && (
          <div className="chips">{(['rect', 'ellipse', 'polygon'] as const).map(m => <button key={m} className={'chip' + (shapeMode === m ? ' on' : '')} onClick={() => st.set({ shapeMode: m })}>{m}</button>)}</div>
        )}
        {tool === 'satin' && (
          <label className="opt">Column width <input type="number" min={0.8} max={10} step={0.1} value={columnWidth} onChange={e => st.set({ columnWidth: Math.max(0.8, Math.min(10, +e.target.value || 2.5)) })} /> mm</label>
        )}
        {tool === 'outline' && (
          <div className="chips">{(['running', 'triple'] as const).map(m => <button key={m} className={'chip' + (outlineStitch === m ? ' on' : '')} onClick={() => st.set({ outlineStitch: m })}>{m === 'triple' ? 'triple run' : 'running'}</button>)}</div>
        )}
        {tool === 'motif' && (
          <>
            <div className="chips">{MOTIFS.map(m => <button key={m} className={'chip' + (motifName === m ? ' on' : '')} onClick={() => st.set({ motifName: m })}>{m}</button>)}</div>
            <label className="opt">Repeat <input type="number" min={1} max={20} step={0.5} value={motifSize} onChange={e => st.set({ motifSize: Math.max(1, Math.min(20, +e.target.value || 3)) })} /> mm</label>
          </>
        )}
        {tool === 'add' && (
          <div className="chips">{Object.keys(TEMPLATES).map(m => <button key={m} className={'chip' + (template === m ? ' on' : '')} onClick={() => st.set({ template: m })}>{m}</button>)}</div>
        )}
        {tool === 'magic' && (
          <div className="chips" title="What happens where the new element overlaps objects that are already stitched">
            {([['cut-new', 'Fill gaps only', 'The new element only fills what is not stitched yet (for missing parts)'],
               ['cut-existing', 'Replace under it', 'Existing objects lose the part under the new element (for splitting a merged object)'],
               ['keep', 'Overlap', 'No cutting: stitched on top of existing objects']] as const).map(([k, l, t]) => (
              <button key={k} className={'chip' + (magicMode === k ? ' on' : '')} title={t} onClick={() => st.set({ magicMode: k })}>{l}</button>))}
          </div>
        )}
        {tool === 'magic' && magic?.result && magic.result.candidates.length > 0 && (() => {
          const c = magic.result.candidates[magic.idx]
          return (
            <>
              <div className="chips">{magic.result.candidates.map((k, i) => (
                <button key={i} className={'chip' + (i === magic.idx ? ' on' : '')} title={`${k.areaMm2.toFixed(1)} mm²`} onClick={() => st.set({ magic: { ...magic, idx: i } })}>
                  {i === 0 ? 'small' : i === magic.result!.candidates.length - 1 ? 'large' : 'mid'} {k.areaMm2 < 100 ? k.areaMm2.toFixed(1) : Math.round(k.areaMm2)} mm²</button>))}</div>
              <small><span className="swatch" style={{ background: c.object.color }} /> {c.object.color} · {c.object.stitchType}{c.object.meta?.threadMatched ? ' · existing thread' : ' · new thread'}</small>
              {c.cutByView && <small className="warn-text">Touches the edge of the view: zoom out if the element continues outside.</small>}
              <div className="chips"><button className="chip on" onClick={() => st.magicAccept()}>Add object (Enter)</button><button className="chip" onClick={() => st.magicCancel()}>Cancel (Esc)</button></div>
            </>
          )
        })()}
        {tool === 'branch' && <small className={selection.length >= 2 ? 'ok-text' : 'warn-text'}>{selection.length} selected {selection.length >= 2 ? '→ click the start point' : '(select 2+ first)'}</small>}
        {tool === 'knife' && <small className={selection.length === 1 ? 'ok-text' : 'warn-text'}>{selection.length === 1 ? 'Drag a line across the object' : 'Select exactly one closed object'}</small>}
      </div>
    </div>
  )
}
