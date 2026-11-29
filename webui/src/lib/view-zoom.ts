/**
 * Pure 2D pan, focal-point zoom, and two-finger pinch math shared by the
 * canvas editor (`canvas/core/geometry.ts`) and lightbox (`features/lightbox/zoom.ts`).
 */

export type Point = { x: number; y: number }
export type Size = { width: number; height: number }
export type View = { scale: number; x: number; y: number }

export const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value))

export const distance = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y)
export const midpoint = (a: Point, b: Point): Point => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 })

/** Zooms by `factor` within `[minScale, maxScale]` keeping the point under `at` in place. */
export function zoomViewAt(view: View, factor: number, at: Point, minScale: number, maxScale: number): View {
  const scale = clamp(view.scale * factor, minScale, maxScale)
  const k = scale / view.scale
  return { scale, x: at.x - (at.x - view.x) * k, y: at.y - (at.y - view.y) * k }
}

/** Two-finger pinch gesture: zooms around the initial midpoint `from` and pans with `to`. */
export function pinchViewWithin(
  start: View,
  from: readonly [Point, Point],
  to: readonly [Point, Point],
  minScale: number,
  maxScale: number,
): View {
  const before = distance(from[0], from[1])
  const factor = before > 0 ? distance(to[0], to[1]) / before : 1
  const m0 = midpoint(from[0], from[1])
  const m1 = midpoint(to[0], to[1])
  const zoomed = zoomViewAt(start, factor, m0, minScale, maxScale)
  return { scale: zoomed.scale, x: zoomed.x + m1.x - m0.x, y: zoomed.y + m1.y - m0.y }
}
