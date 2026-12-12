import { Fragment, useState } from 'react'
import { sortedObjects, useStore } from '../store'
import { EmbObject } from '../types'
import { Section } from './ui'

interface Block { color: string; objs: EmbObject[]; stitches: number }

/** Colour blocks in sewing order (consecutive objects with the same thread) and the needle each uses. */
export function colourBlocks(objs: EmbObject[], counts: Record<string, number>): Block[] {
  const out: Block[] = []
  for (const o of objs) {
    if (!o.visible) continue
    const c = o.color.toLowerCase()
    if (out.length && out[out.length - 1].color === c) { out[out.length - 1].objs.push(o); out[out.length - 1].stitches += counts[o.id] || 0 }
    else out.push({ color: c, objs: [o], stitches: counts[o.id] || 0 })
  }
  return out
}

export function needleFor(blocks: Block[], needleMap: Record<string, number>, needles: number): Record<string, number> {
  const map: Record<string, number> = {}
  for (const [k, v] of Object.entries(needleMap || {})) map[k.toLowerCase()] = v
  const used = new Set(Object.values(map))
  for (const b of blocks) {
    if (map[b.color] == null) {
      let n = 1
      while (used.has(n) && n <= needles) n++
      map[b.color] = n <= needles ? n : ((Object.keys(map).length % Math.max(needles, 1)) + 1)
      used.add(map[b.color])
    }
  }
  return map
}

export default function SequencePanel() {
  const { design, stitches, selection } = useStore()
  const st = useStore.getState()
  const [open, setOpen] = useState<number | null>(null)
  const objs = sortedObjects(design)
  const counts = Object.fromEntries(objs.map(o => [o.id, stitches[o.id]?.count || 0]))
  const blocks = colourBlocks(objs, counts)
  const m = design.machine
  const nmap = needleFor(blocks, m.needleMap || {}, m.needles)
  const colours = new Set(blocks.map(b => b.color))
  const shared = Object.entries(nmap).filter(([c]) => colours.has(c)).reduce<Record<number, string[]>>((a, [c, n]) => ((a[n] ||= []).push(c), a), {})
  const conflicts = Object.values(shared).filter(cs => cs.length > 1).length

  const moveBlock = (i: number, dir: -1 | 1) => {
    const j = i + dir
    if (j < 0 || j >= blocks.length) return
    const bl = [...blocks]; [bl[i], bl[j]] = [bl[j], bl[i]]
    const order = bl.flatMap(b => b.objs.map(o => o.id))
    const hidden = objs.filter(o => !o.visible).map(o => o.id)
    st.applyOps([{ kind: 'setSequence', order: [...order, ...hidden] }], 'Colour block moved (check overlaps: stacking order changes what is on top)')
  }
  const setNeedle = (color: string, n: number) => st.commit(d => ({ ...d, machine: { ...d.machine, needleMap: { ...(d.machine.needleMap || {}), [color]: n } } }), 'needle')

  return (
    <div className="inspector">
      <Section title={`Colour sequence · ${blocks.length} blocks · ${colours.size} colours`}>
        <div className="row"><button className="btn sm primary" onClick={() => st.optimizeSequence()}>Optimise sequence + auto start/end</button></div>
        {conflicts > 0 && <div className="warn-box small">⚠ {conflicts} needle(s) carry more than one colour: the operator must re-thread during the run.</div>}
        {colours.size > m.needles && <div className="warn-box small">⚠ {colours.size} colours but only {m.needles} needles.</div>}
        <table className="seq"><thead><tr><th>#</th><th>Thread</th><th>Needle</th><th>Objects</th><th>Stitches</th><th /></tr></thead>
          <tbody>
            {blocks.map((b, i) => (
              <Fragment key={'f' + i}>
                <tr key={'b' + i} className={b.objs.some(o => selection.includes(o.id)) ? 'on' : ''}>
                  <td>{i + 1}</td>
                  <td><button className="linkbtn" onClick={() => setOpen(open === i ? null : i)}><i className="sw" style={{ background: b.color }} /> {b.color}</button></td>
                  <td><select value={nmap[b.color]} onChange={e => setNeedle(b.color, +e.target.value)}>{Array.from({ length: m.needles }, (_, k) => <option key={k} value={k + 1}>N{k + 1}</option>)}</select></td>
                  <td><button className="mini" onClick={() => st.select(b.objs.map(o => o.id))}>{b.objs.length} sel</button></td>
                  <td>{b.stitches.toLocaleString()}</td>
                  <td><button className="ic" title="Sew earlier" onClick={() => moveBlock(i, -1)}>▲</button><button className="ic" title="Sew later" onClick={() => moveBlock(i, 1)}>▼</button></td>
                </tr>
                {open === i && b.objs.map(o => (
                  <tr key={o.id} className={'sub' + (selection.includes(o.id) ? ' on' : '')} onClick={() => st.select([o.id])}>
                    <td /><td colSpan={3}>{o.name} <span className={'tag ' + o.stitchType}>{o.stitchType}</span></td><td>{counts[o.id]}</td><td />
                  </tr>
                ))}
              </Fragment>
            ))}
          </tbody>
        </table>
        <div className="muted tiny">Needle numbers are written into TBF and U01 files and printed on the production worksheet. DST has no colours or needle numbers: program the same sequence on the machine.</div>
      </Section>
    </div>
  )
}
