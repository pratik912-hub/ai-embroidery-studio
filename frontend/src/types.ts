export type Pt = [number, number]
export type StitchType = 'running' | 'satin' | 'tatami' | 'fishbone' | 'zigzag'
export type Underlay = 'none' | 'center' | 'edge' | 'zigzag'
export type P3 = [number, number, number] // x, y, flag (1 = jump)

export interface EmbObject {
  id: string
  name: string
  category: string
  stitchType: StitchType
  points: Pt[] // millimetres, design space (origin = hoop centre, y down)
  closed: boolean
  holes: Pt[][]
  color: string
  angle: number
  density: number
  underlay: Underlay
  stitchLength: number
  strokeWidth: number
  pullComp: number
  followShape?: boolean
  fishboneSlant?: number
  satinSplit?: number
  sequence: number
  locked: boolean
  visible: boolean
  meta?: Record<string, any>
}

export interface StitchData { underlay: P3[]; top: P3[]; count: number; length: number }

export interface Machine {
  name: string; manufacturer: string
  hoopWidth: number; hoopHeight: number; maxWidth: number; maxHeight: number
  needles: number; threadColors: string[]; format: string
  maxStitchLength: number; maxStitches: number; maxJumps: number; maxTrims: number; trimDistance: number; speedSpm: number
}

export interface Reference { dataUrl: string; widthMm: number; heightMm: number; opacity: number }

export interface StageInfo { stage: string; method: string; source: string; ms: number; detail: string; limitation: string }
export interface Analysis {
  stages: StageInfo[]; palette: string[]; regionCount: number; segmentationPreview?: string; foregroundMask?: string
  summary: string; source: 'rule-based' | 'demo' | 'manual'
}

export interface Design {
  name: string
  objects: EmbObject[]
  machine: Machine
  reference: Reference | null
  analysis: Analysis | null
  fabric: string
}

export interface Fix { label: string; ops: Op[] }
export interface Issue { id: string; severity: 'error' | 'warn' | 'info'; code: string; title: string; message: string; objectIds: string[]; fix: Fix | null }
export interface Stats {
  stitches: number; jumps: number; trims: number; colorChanges: number; objects: number; threadColors: number; colors: string[]
  widthMm: number; heightMm: number; estThreadM: number; estMinutes: number; estimateNote: string; stitchLengthTotalMm: number; maxStitchMm: number
}
export interface CheckResult { stats: Stats; issues: Issue[] }

export type Op =
  | { kind: 'set'; ids: string[]; props: Partial<EmbObject> }
  | { kind: 'scaleProp'; prop: 'density' | 'stitchLength'; factor: number; types?: string[]; ids?: string[] }
  | { kind: 'setSequence'; order: string[] }
  | { kind: 'select'; ids: string[] }
  | { kind: 'delete'; ids: string[] }
  | { kind: 'fitToHoop' }
  | { kind: 'openDialog'; dialog: string }

export type Tool = 'select' | 'move' | 'rotate' | 'resize' | 'pan' | 'shape' | 'path' | 'add' | 'digitize'
