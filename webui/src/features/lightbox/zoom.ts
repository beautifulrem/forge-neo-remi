/** Pan / zoom math of the lightbox (pure). Offsets are screen pixels from the viewport centre. */
import { clamp, pinchViewWithin, type Point, type Size, type View as ViewState, zoomViewAt } from "@/lib/view-zoom"

export type { Point, Size, ViewState }

export const MIN_SCALE = 0.05
export const MAX_SCALE = 16

/** Scale that fits the image inside the viewport, never enlarging it. */
export function fitScale(image: Size, viewport: Size): number {
  if (image.width <= 0 || image.height <= 0 || viewport.width <= 0 || viewport.height <= 0) return 1
  return Math.min(1, viewport.width / image.width, viewport.height / image.height)
}

/** Keeps the image covering the viewport where it is larger, centred where it is smaller. */
export function clampPan(view: ViewState, image: Size, viewport: Size): ViewState {
  const maxX = Math.max(0, (image.width * view.scale - viewport.width) / 2)
  const maxY = Math.max(0, (image.height * view.scale - viewport.height) / 2)
  return { scale: view.scale, x: clamp(view.x, -maxX, maxX), y: clamp(view.y, -maxY, maxY) }
}

/** Zooms by `factor` keeping the image point under `at` (relative to the viewport centre) in place. */
export function zoomAt(view: ViewState, factor: number, at: Point = { x: 0, y: 0 }): ViewState {
  return zoomViewAt(view, factor, at, MIN_SCALE, MAX_SCALE)
}

/** The initial view: actual size ("zoomed in") or fitted. */
export function initialView(image: Size, viewport: Size, zoomed: boolean): ViewState {
  return { scale: zoomed ? Math.max(1, fitScale(image, viewport)) : fitScale(image, viewport), x: 0, y: 0 }
}

/** Wheel delta → zoom factor (trackpads send small deltas, mice ±100). */
export function wheelFactor(deltaY: number, deltaMode = 0): number {
  const pixels = deltaMode === 1 ? deltaY * 16 : deltaMode === 2 ? deltaY * 400 : deltaY
  return Math.exp(-clamp(pixels, -200, 200) / 300)
}

/**
 * Two-finger pinch: `start` is the view when the second finger landed, `from`
 * the two touch points then and `to` now (relative to the viewport centre).
 * Zooms by the change in finger distance around the starting midpoint and
 * pans with the midpoint.
 */
export function pinchView(start: ViewState, from: readonly [Point, Point], to: readonly [Point, Point]): ViewState {
  return pinchViewWithin(start, from, to, MIN_SCALE, MAX_SCALE)
}
