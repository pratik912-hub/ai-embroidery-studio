export function hexToRgb(h: string): [number, number, number] {
  const s = h.replace('#', '')
  return [parseInt(s.slice(0, 2), 16), parseInt(s.slice(2, 4), 16), parseInt(s.slice(4, 6), 16)]
}
export function rgbToHex(r: number, g: number, b: number) {
  return '#' + [r, g, b].map(v => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0')).join('')
}
export function toLab(hex: string): [number, number, number] {
  const f = (c: number) => { c /= 255; return c > 0.04045 ? Math.pow((c + 0.055) / 1.055, 2.4) : c / 12.92 }
  const [R, G, B] = hexToRgb(hex).map(f)
  const x = (0.4124 * R + 0.3576 * G + 0.1805 * B) / 0.95047, y = 0.2126 * R + 0.7152 * G + 0.0722 * B, z = (0.0193 * R + 0.1192 * G + 0.9505 * B) / 1.08883
  const t = (v: number) => (v > 0.008856 ? Math.cbrt(v) : 7.787 * v + 16 / 116)
  return [116 * t(y) - 16, 500 * (t(x) - t(y)), 200 * (t(y) - t(z))]
}
export function deltaE(a: string, b: string) {
  const p = toLab(a), q = toLab(b)
  return Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2])
}
export function nearest<T extends { hex: string }>(hex: string, palette: T[]): T {
  let best = palette[0], bd = Infinity
  for (const p of palette) { const d = deltaE(hex, p.hex); if (d < bd) { bd = d; best = p } }
  return best
}
export function contrastText(hex: string) {
  const [r, g, b] = hexToRgb(hex)
  return r * 0.299 + g * 0.587 + b * 0.114 > 150 ? '#111' : '#fff'
}
export function shade(hex: string, f: number) {
  const [r, g, b] = hexToRgb(hex)
  return rgbToHex(r * f, g * f, b * f)
}

/** Generic thread-colour chart. These are NOT brand/catalogue thread codes (Madeira, Isacord, ...). */
export const GENERIC_THREADS: { name: string; hex: string }[] = [
  ['White', '#ffffff'], ['Ivory', '#f5efd9'], ['Cream', '#eadfbf'], ['Light grey', '#c8c8c8'], ['Grey', '#8c8c8c'], ['Charcoal', '#404040'], ['Black', '#111111'],
  ['Light pink', '#f4b6c7'], ['Pink', '#e86a9a'], ['Hot pink', '#d4237a'], ['Rose', '#c2475f'], ['Red', '#d11f26'], ['Maroon', '#7a1426'], ['Wine', '#531230'],
  ['Peach', '#f6b99a'], ['Coral', '#ee6f5a'], ['Orange', '#f08a1c'], ['Marigold', '#f2a900'], ['Yellow', '#f6d51e'], ['Gold', '#c99a2e'], ['Mustard', '#b98a15'],
  ['Lime', '#9cc936'], ['Light green', '#7cc47a'], ['Green', '#2f9a47'], ['Bottle green', '#16603a'], ['Olive', '#6b7a2a'], ['Teal', '#16857f'],
  ['Sky blue', '#7fc3ea'], ['Blue', '#2b6fd0'], ['Royal blue', '#1d3f9a'], ['Navy', '#14224f'], ['Lavender', '#b49ae0'], ['Purple', '#7a3fa8'], ['Magenta', '#a2287f'],
  ['Tan', '#cfa878'], ['Brown', '#7a4b2a'], ['Dark brown', '#3f2616'], ['Silver', '#b9bcc2'], ['Zari gold', '#d4a82f'],
].map(([name, hex]) => ({ name, hex }))
