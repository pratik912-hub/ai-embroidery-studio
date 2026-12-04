import { useState } from 'react'
import { sortedObjects, useStore } from '../store'

export default function LayerList() {
  const { design, selection, stitches, soloId } = useStore()
  const st = useStore.getState()
  const [editing, setEditing] = useState<string | null>(null)
  const objs = sortedObjects(design)
  return (
    <div className="layers">
      <div className="panel-title">Objects / layers <small>(stitch order)</small>
        <span className="spacer" />
        <button className="mini" title="Select all" onClick={() => st.select(objs.map(o => o.id))}>all</button>
      </div>
      <div className="layer-scroll">
        {objs.length === 0 && <div className="muted pad">No objects yet.</div>}
        {objs.map((o, i) => {
          const on = selection.includes(o.id)
          return (
            <div key={o.id} className={'layer' + (on ? ' on' : '') + (o.visible ? '' : ' hidden')} onClick={e => st.select([o.id], e.shiftKey || e.ctrlKey || e.metaKey)}>
              <span className="seq">{i + 1}</span>
              <button className="ic" title="Show/hide" onClick={e => { e.stopPropagation(); st.updateObjects([o.id], { visible: !o.visible }) }}>{o.visible ? '👁' : '·'}</button>
              <button className="ic" title="Lock/unlock" onClick={e => { e.stopPropagation(); st.updateObjects([o.id], { locked: !o.locked }) }}>{o.locked ? '🔒' : '🔓'}</button>
              <span className="sw" style={{ background: o.color }} />
              {editing === o.id ? (
                <input autoFocus defaultValue={o.name} onClick={e => e.stopPropagation()} onBlur={e => { st.updateObjects([o.id], { name: e.target.value || o.name }); setEditing(null) }}
                  onKeyDown={e => { if (e.key === 'Enter') (e.target as HTMLInputElement).blur() }} />
              ) : (
                <span className="lname" onDoubleClick={() => setEditing(o.id)} title="Double-click to rename">{o.name}</span>
              )}
              <span className={'tag ' + o.stitchType}>{o.stitchType}</span>
              <span className="cnt">{stitches[o.id] ? stitches[o.id].count : '…'}</span>
              <button className={'ic' + (soloId === o.id ? ' hot' : '')} title="Solo: view this layer only" onClick={e => { e.stopPropagation(); st.set({ soloId: soloId === o.id ? null : o.id }) }}>S</button>
              <button className="ic" title="Stitch earlier" onClick={e => { e.stopPropagation(); st.moveSequence(o.id, -1) }}>▲</button>
              <button className="ic" title="Stitch later" onClick={e => { e.stopPropagation(); st.moveSequence(o.id, 1) }}>▼</button>
            </div>
          )
        })}
      </div>
    </div>
  )
}
