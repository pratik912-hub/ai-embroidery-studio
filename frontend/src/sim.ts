import { EmbObject, StitchData } from './types'

export interface SimStream {
  n: number
  x: Float32Array; y: Float32Array
  jump: Uint8Array // 1 = travel (jump) move to this point
  colorIdx: Uint16Array
  colors: string[]
  objIdx: Int32Array
  objIds: string[]
  colorChanges: number[] // stream indices where a colour change happens
}

/** Builds the stitch order the same way the backend compiler does (sequence order; joins -> jumps/colour changes). */
export function buildStream(objects: EmbObject[], stitches: Record<string, StitchData>): SimStream {
  const sorted = objects.filter(o => o.visible).sort((a, b) => a.sequence - b.sequence)
  const X: number[] = [], Y: number[] = [], J: number[] = [], C: number[] = [], O: number[] = []
  const colors: string[] = [], objIds: string[] = [], changes: number[] = []
  let last: [number, number] | null = null
  let lastColor = ''
  for (const o of sorted) {
    const st = stitches[o.id]
    if (!st) continue
    const pts = [...st.underlay, ...st.top]
    if (!pts.length) continue
    const col = o.color.toLowerCase()
    let ci = colors.indexOf(col)
    if (ci < 0) { colors.push(col); ci = colors.length - 1 }
    if (lastColor && col !== lastColor) changes.push(X.length)
    lastColor = col
    objIds.push(o.id)
    const oi = objIds.length - 1
    pts.forEach((p, k) => {
      const far = last ? Math.hypot(p[0] - last[0], p[1] - last[1]) > 0.15 : true
      X.push(p[0]); Y.push(p[1]); C.push(ci); O.push(oi)
      J.push((k === 0 && far) || p[2] === 1 ? 1 : 0)
      last = [p[0], p[1]]
    })
  }
  return { n: X.length, x: Float32Array.from(X), y: Float32Array.from(Y), jump: Uint8Array.from(J), colorIdx: Uint16Array.from(C), colors, objIdx: Int32Array.from(O), objIds, colorChanges: changes }
}
