import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { useStore } from '../store'
import { Op } from '../types'
import { Badge } from './ui'

interface Msg { role: 'user' | 'assistant'; content: string; source?: string; applied?: number; undoable?: boolean }
const SUGGEST = [
  'Digitize this flower using satin stitches', 'Use tatami stitches for the leaves', 'Optimize the stitch sequence', 'Reduce the number of thread colors',
  'Make the design suitable for a kurti', 'Make the embroidery less dense', 'Suggest a thread combination', 'Improve the border',
  'Find overlapping objects', 'Prepare this design for machine export', 'How many stitches is this?',
]
let history: Msg[] = []

function Rich({ text }: { text: string }) {
  const parts = text.split(/(#[0-9a-fA-F]{6})/g)
  return <>{parts.map((p, i) => (/^#[0-9a-fA-F]{6}$/.test(p) ? <span key={i} className="inl-sw"><i style={{ background: p }} />{p}</span> : <span key={i}>{p}</span>))}</>
}

export default function AssistantPanel() {
  const [msgs, setMsgs] = useState<Msg[]>(history)
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const end = useRef<HTMLDivElement>(null)
  const { health } = useStore()
  useEffect(() => { history = msgs; end.current?.scrollIntoView({ block: 'end' }) }, [msgs])

  const send = async (t: string) => {
    if (!t.trim() || busy) return
    const st = useStore.getState()
    const next: Msg[] = [...msgs, { role: 'user', content: t }]
    setMsgs(next); setText(''); setBusy(true)
    try {
      const d = st.design
      const r = await api.assistant(t, { name: d.name, objects: d.objects, machine: d.machine }, st.selection, next.slice(-8).map(m => ({ role: m.role, content: m.content })))
      const ops = (r.ops || []) as Op[]
      const mutating = ops.filter(o => !['select', 'openDialog'].includes(o.kind)).length
      if (ops.some(o => o.kind === 'delete') && !confirm('The assistant wants to delete objects. Apply?')) {
        setMsgs([...next, { role: 'assistant', content: r.message + '\n(Not applied.)', source: r.source }])
      } else {
        if (ops.length) st.applyOps(ops)
        setMsgs([...next, { role: 'assistant', content: r.message, source: r.source, applied: mutating, undoable: mutating > 0 }])
      }
    } catch (e: any) {
      setMsgs([...next, { role: 'assistant', content: 'Request failed: ' + e.message, source: 'rule-based' }])
    } finally { setBusy(false) }
  }

  return (
    <div className="assistant">
      <div className="panel-note">
        Mode: <Badge kind={health?.assistant === 'claude' ? 'claude' : 'rule-based'} />
        {health?.assistant !== 'claude' && <span className="muted tiny"> No LLM key configured (set ANTHROPIC_API_KEY before starting the backend for free-form requests). The rule-based assistant understands the prompts below and edits the real design.</span>}
      </div>
      <div className="chat">
        {msgs.length === 0 && <div className="muted small pad">Ask about the current design. I see its objects, colours, stitch types and selection ({useStore.getState().selection.length ? useStore.getState().selection.length + ' selected' : 'nothing selected: commands target matching objects or all'}).</div>}
        {msgs.map((m, i) => (
          <div key={i} className={'msg ' + m.role}>
            <div className="who">{m.role === 'user' ? 'You' : 'Assistant'} {m.source && <Badge kind={m.source} />}</div>
            <div className="body">{m.content.split('\n').map((l, k) => <div key={k}><Rich text={l} /></div>)}</div>
            {m.undoable && <div className="row"><span className="muted tiny">✓ applied</span><button className="mini" onClick={() => { useStore.getState().undo(); setMsgs(ms => ms.map((x, j) => (j === i ? { ...x, undoable: false } : x))) }}>↶ Undo</button></div>}
          </div>
        ))}
        {busy && <div className="muted small pad">Thinking…</div>}
        <div ref={end} />
      </div>
      <div className="chips">{SUGGEST.map(s => <button key={s} className="chip" onClick={() => send(s)}>{s}</button>)}</div>
      <div className="chatinput">
        <input value={text} placeholder="e.g. use tatami for the leaves" onChange={e => setText(e.target.value)} onKeyDown={e => e.key === 'Enter' && send(text)} />
        <button className="btn primary" disabled={busy} onClick={() => send(text)}>Send</button>
      </div>
    </div>
  )
}
