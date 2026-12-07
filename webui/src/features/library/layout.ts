/** Pure justified-row and masonry-column gallery layout math. */
export function aspectOf(w: number | null | undefined, h: number | null | undefined): number {
  return !w || !h || w <= 0 || h <= 0 ? 1 : Math.min(5, Math.max(0.2, w / h))
}

export type JustifiedRow = { start: number; end: number; height: number; widths: number[] }

export function justifiedRows(aspects: readonly number[], containerWidth: number, targetHeight: number, gap: number): JustifiedRow[] {
  const rows: JustifiedRow[] = []
  if (containerWidth <= 0 || targetHeight <= 0) return rows
  let start = 0
  let sum = 0
  for (let i = 0; i < aspects.length; i++) {
    sum += aspects[i]!
    const avail = containerWidth - gap * (i - start)
    if (sum * targetHeight >= avail) {
      const h = avail / sum
      rows.push({ start, end: i + 1, height: h, widths: aspects.slice(start, i + 1).map((a) => a * h) })
      start = i + 1
      sum = 0
    }
  }
  if (start < aspects.length) rows.push({ start, end: aspects.length, height: targetHeight, widths: aspects.slice(start).map((a) => a * targetHeight) })
  return rows
}

export function rowOf(rows: readonly JustifiedRow[], index: number): number {
  let lo = 0
  let hi = rows.length - 1
  while (lo <= hi) {
    const mid = (lo + hi) >> 1
    const row = rows[mid]!
    if (index < row.start) hi = mid - 1
    else if (index >= row.end) lo = mid + 1
    else return mid
  }
  return -1
}

export function justifiedNeighbor(rows: readonly JustifiedRow[], index: number, direction: -1 | 1, gap: number): number | null {
  const at = rowOf(rows, index)
  const row = rows[at]
  const next = rows[at + direction]
  if (!row || !next) return null
  let x = 0
  for (let i = 0; i < index - row.start; i++) x += row.widths[i]! + gap
  const mid = x + row.widths[index - row.start]! / 2
  let left = 0
  for (let i = 0; i < next.widths.length; i++) {
    const right = left + next.widths[i]!
    if (mid < right + gap / 2) return next.start + i
    left = right + gap
  }
  return next.end - 1
}

export function masonryColumns(containerWidth: number, columnTarget: number, gap: number): { count: number; width: number } {
  const count = Math.max(1, Math.round((containerWidth + gap) / (columnTarget + gap)))
  return { count, width: Math.max(1, (containerWidth - gap * (count - 1)) / count) }
}

export const TILE_SIZES = { s: 140, m: 210, l: 300 } as const
export type TileSize = keyof typeof TILE_SIZES

export const thumbWidth = (cssWidth: number, ratio = typeof window === "undefined" ? 1 : window.devicePixelRatio || 1): number =>
  Math.min(1024, Math.ceil(cssWidth * Math.min(ratio, 2)))
