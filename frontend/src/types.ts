export type Pt = [number, number]
export type StitchType = 'running' | 'triple' | 'satin' | 'tatami' | 'fishbone' | 'radial' | 'zigzag' | 'motif' | 'manual' | 'applique'
export type Underlay = 'none' | 'center' | 'edge' | 'zigzag' | 'tatami' | 'edge+zigzag' | 'edge+tatami'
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
  radialInner?: number   // radial satin: inner radius as a fraction of the outer radius (when there is no centre hole)
  longShort?: boolean    // radial satin: stagger the inner ends (long-short) so needle holes don't pile up
  entry?: Pt | null // preferred start point (mm); the generator picks direction/start from it
  exit?: Pt | null // preferred end point (mm)
  motif?: string // motif run pattern name
  motifSize?: number // motif repeat length (mm)
  group?: string | null // objects with the same group id select/move together
  sequence: number
  locked: boolean
  visible: boolean
  meta?: Record<string, any>
}

export interface StitchData { underlay: P3[]; top: P3[]; count: number; length: number; stops?: number[] | null; entry?: [number, number] | null; exit?: [number, number] | null; error?: string }

export interface Machine {
  name: string; manufacturer: string
  hoopWidth: number; hoopHeight: number; maxWidth: number; maxHeight: number
  needles: number; threadColors: string[]; format: string
  maxStitchLength: number; maxStitches: number; maxJumps: number; maxTrims: number; trimDistance: number; speedSpm: number
  minStitchLength?: number; heads?: number; tieIn?: boolean; tieOff?: boolean; trimAtColorChange?: boolean; needleMap?: Record<string, number>
}

export interface Reference { dataUrl: string; widthMm: number; heightMm: number; opacity: number; originalId?: string; originalName?: string; crop?: number[] | null }

export interface StageInfo { stage: string; method: string; source: string; ms: number; detail: string; limitation: string }
export interface Region { id: string | number; bboxMm: [number, number, number, number]; areaMm2?: number; objectCount?: number; label?: string }
export interface Analysis {
  stages: StageInfo[]; palette: string[]; regionCount: number; segmentationPreview?: string; foregroundMask?: string
  summary: string; source: 'rule-based' | 'demo' | 'manual'; regions?: Region[]
  selfCheck?: SelfCheck
}

export interface CheckSpot { bboxMm: [number, number, number, number]; areaMm2?: number; gapMm?: number; color?: string | null; objectIds?: string[] }
export interface SelfCheck {
  score: number; coveragePct: number; extraPct: number; thickMm2: number; breakCount: number; lineJoins?: number
  missed: CheckSpot[]; extra: CheckSpot[]; thick: CheckSpot[]; breaks: CheckSpot[]; fixes: string[]; preview?: string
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
export interface NeedleBlock { color: string; needle: number; stitches: number }
export interface Stats {
  stitches: number; jumps: number; trims: number; colorChanges: number; objects: number; threadColors: number; colors: string[]
  widthMm: number; heightMm: number; estThreadM: number; estMinutes: number; estimateNote: string; stitchLengthTotalMm: number; maxStitchMm: number
  stops?: number; heads?: number; piecesPerHour?: number; needlePlan?: NeedleBlock[]; needlesUsed?: number
}
export interface Evaluation {
  visual: null | { score: number; coverageF1: number; precision: number; recall: number; colour: number; structure: number; render?: string; method: string; note: string }
  stitchQuality: { score: number; jumpsPer1000: number; issueCounts: Record<string, number>; note: string }
  machine: { score: number; ready: boolean; items: { check: string; ok: boolean; detail: string; critical: boolean }[]; note: string }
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

export type Tool =
  | 'select' | 'reshape' | 'nodes' | 'freehand' | 'outline' | 'satin' | 'tatami' | 'running' | 'manual' | 'motif' | 'applique'
  | 'branch' | 'knife' | 'measure' | 'zoom' | 'pan' | 'move' | 'rotate' | 'resize' | 'shape' | 'path' | 'add' | 'digitize' | 'magic'

/** Click tool (SAM): candidate outlines for the clicked element, small -> large. */
export interface ClickCandidate { object: EmbObject; areaMm2: number; score: number; cutByView: boolean }
export interface ClickResult { key: string; candidates: ClickCandidate[]; best: number; encodeMs: number; decodeMs: number }
export interface MagicState { points: [number, number, number][]; result: ClickResult | null; idx: number; busy: boolean }
