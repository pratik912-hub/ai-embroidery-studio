import { useEffect, useState } from 'react'

export function Num({ value, onCommit, step = 0.1, min, max, suffix, digits = 2, width }: { value: number; onCommit: (v: number) => void; step?: number; min?: number; max?: number; suffix?: string; digits?: number; width?: number }) {
  const [txt, setTxt] = useState(String(+value.toFixed(digits)))
  useEffect(() => { setTxt(String(+value.toFixed(digits))) }, [value, digits])
  const commit = () => {
    let v = parseFloat(txt)
    if (!isFinite(v)) { setTxt(String(+value.toFixed(digits))); return }
    if (min != null) v = Math.max(min, v)
    if (max != null) v = Math.min(max, v)
    if (Math.abs(v - value) > 1e-9) onCommit(v)
    setTxt(String(+v.toFixed(digits)))
  }
  return (
    <span className="num" style={width ? { width } : undefined}>
      <input value={txt} onChange={e => setTxt(e.target.value)} onBlur={commit}
        onKeyDown={e => { if (e.key === 'Enter') (e.target as HTMLInputElement).blur(); if (e.key === 'ArrowUp') { e.preventDefault(); const v = value + step; onCommit(max != null ? Math.min(max, v) : v) } if (e.key === 'ArrowDown') { e.preventDefault(); const v = value - step; onCommit(min != null ? Math.max(min, v) : v) } }} />
      {suffix && <i>{suffix}</i>}
    </span>
  )
}

export function Row({ label, children, hint }: { label: string; children: React.ReactNode; hint?: string }) {
  return (
    <div className="prop" title={hint}>
      <label>{label}</label>
      <div className="ctl">{children}</div>
    </div>
  )
}

export function Section({ title, children, open = true, right }: { title: string; children: React.ReactNode; open?: boolean; right?: React.ReactNode }) {
  const [o, setO] = useState(open)
  return (
    <div className="section">
      <div className="section-h" onClick={() => setO(!o)}><span>{o ? '▾' : '▸'}</span> {title}<span className="spacer" />{right}</div>
      {o && <div className="section-b">{children}</div>}
    </div>
  )
}

export function Badge({ kind }: { kind: string }) {
  const k = kind === 'claude' ? 'ai' : kind
  const label = kind === 'claude' ? 'Real AI (LLM)' : kind === 'rule-based' ? 'Rule-based' : kind === 'demo' ? 'Demo data' : kind === 'manual' ? 'Manual' : kind === 'ai' ? 'AI model (SAM)' : kind
  return <span className={'badge ' + k}>{label}</span>
}
