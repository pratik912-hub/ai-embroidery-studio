import { CheckResult, ClickResult, Design, EmbObject, Evaluation, Machine, StitchData } from './types'

async function j<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let msg = r.statusText
    try { const d = await r.json(); msg = d.detail || JSON.stringify(d) } catch { /* ignore */ }
    throw new Error(msg)
  }
  return r.json()
}
const post = <T,>(url: string, body: unknown) => fetch(url, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }).then(r => j<T>(r))

export interface DigitizeParams { targetWidthMm: number; maxColors: number; minObjectMm2: number; removeBackground: 'auto' | 'off'; detail: number; crop?: number[]; fabric?: string; useSam?: boolean }
export interface DigitizeResult {
  source: string; objects: EmbObject[]
  reference: { dataUrl: string; widthMm: number; heightMm: number; originalId?: string; originalName?: string; crop?: number[] | null }
  analysis: any
}
export const api = {
  health: () => fetch('/api/health').then(r => j<any>(r)),
  formats: () => fetch('/api/formats').then(r => j<Record<string, any>>(r)),
  digitize: (file: File, p: DigitizeParams) => {
    const f = new FormData()
    f.append('file', file)
    Object.entries(p).forEach(([k, v]) => { if (v !== undefined && v !== null) f.append(k, Array.isArray(v) ? v.map(n => n.toFixed(4)).join(',') : String(v)) })
    return fetch('/api/digitize', { method: 'POST', body: f }).then(r => j<DigitizeResult>(r))
  },
  digitizeSample: (p: DigitizeParams) => post<DigitizeResult>('/api/digitize-sample', p),
  stitch: (objects: EmbObject[]) => post<{ results: Record<string, StitchData> }>('/api/stitch', { objects }),
  evaluate: (design: any) => post<Evaluation>('/api/evaluate', design),
  autoparams: (objects: EmbObject[], fabric: string, ids?: string[]) => post<{ objects: EmbObject[] }>('/api/autoparams', { objects, fabric, ids }),
  fabrics: () => fetch('/api/fabrics').then(r => j<Record<string, any>>(r)),
  optimize: (design: any) => post<{ order: string[]; entryExit: Record<string, { entry: [number, number] | null; exit: [number, number] | null }>; before: any; after: any }>('/api/optimize', design),
  splitLine: (object: EmbObject, line: [number, number][]) => post<{ parts: { points: [number, number][]; holes: [number, number][][] }[] }>('/api/split-line', { object, line }),
  check: (design: Pick<Design, 'objects' | 'machine'> & { name?: string }) => post<CheckResult>('/api/check', design),
  recommend: (obj: EmbObject) => post<{ stitchType: string; reason: string; params: Record<string, any> }>('/api/recommend', obj),
  samClick: (body: any) => post<ClickResult>('/api/sam/click', body),
  samPlace: (body: any) => post<{ add: (EmbObject & { _after?: string })[]; update: (Partial<EmbObject> & { id: string })[]; remove: string[]; afterId: string | null; notes: string[] }>('/api/sam/place', body),
  split: (obj: EmbObject) => post<{ parts: [number, number][][] }>('/api/split', obj),
  assistant: (message: string, design: any, selection: string[], history: any[]) => post<{ message: string; ops: any[]; source: string }>('/api/assistant', { message, design, selection, history }),
  exportFile: (design: any, format: string, includeStitches = true) =>
    post<{ filename: string; mime: string; dataBase64: string; bytes: number; info: any; stats: any; verification: any }>('/api/export', { design, format, includeStitches }),
  projects: () => fetch('/api/projects').then(r => j<{ name: string; modified: number; bytes: number }[]>(r)),
  saveProject: (name: string, project: unknown) => fetch('/api/projects/' + encodeURIComponent(name), { method: 'PUT', headers: { 'content-type': 'application/json' }, body: JSON.stringify(project) }).then(r => j<any>(r)),
  loadProject: (name: string) => fetch('/api/projects/' + encodeURIComponent(name)).then(r => j<any>(r)),
  deleteProject: (name: string) => fetch('/api/projects/' + encodeURIComponent(name), { method: 'DELETE' }).then(r => j<any>(r)),
}
export type MachineT = Machine
