/** Lightbox pan/zoom math, keyboard bindings, gamepad polling, and sideways-wheel navigation. */
import { useEffect, useRef } from "react"
import { clamp, pinchViewWithin, type Point, type Size, type View as ViewState, zoomViewAt } from "@/lib/view-zoom"

export type { Point, Size, ViewState }

export const MIN_SCALE = 0.05
export const MAX_SCALE = 16

export function fitScale(image: Size, viewport: Size): number {
  if (image.width <= 0 || image.height <= 0 || viewport.width <= 0 || viewport.height <= 0) return 1
  return Math.min(1, viewport.width / image.width, viewport.height / image.height)
}

export function clampPan(view: ViewState, image: Size, viewport: Size): ViewState {
  const maxX = Math.max(0, (image.width * view.scale - viewport.width) / 2)
  const maxY = Math.max(0, (image.height * view.scale - viewport.height) / 2)
  return { scale: view.scale, x: clamp(view.x, -maxX, maxX), y: clamp(view.y, -maxY, maxY) }
}

export const zoomAt = (view: ViewState, factor: number, at: Point = { x: 0, y: 0 }): ViewState =>
  zoomViewAt(view, factor, at, MIN_SCALE, MAX_SCALE)

export const initialView = (image: Size, viewport: Size, zoomed: boolean): ViewState => ({
  scale: zoomed ? Math.max(1, fitScale(image, viewport)) : fitScale(image, viewport),
  x: 0,
  y: 0,
})

export function wheelFactor(deltaY: number, deltaMode = 0): number {
  const pixels = deltaMode === 1 ? deltaY * 16 : deltaMode === 2 ? deltaY * 400 : deltaY
  return Math.exp(-clamp(pixels, -200, 200) / 300)
}

export const pinchView = (start: ViewState, from: readonly [Point, Point], to: readonly [Point, Point]): ViewState =>
  pinchViewWithin(start, from, to, MIN_SCALE, MAX_SCALE)

export const VIEWER_KEYS = {
  ArrowLeft: "previous",
  ArrowRight: "next",
  Home: "first",
  End: "last",
  s: "download",
  S: "download",
  "+": "zoom-in",
  "=": "zoom-in",
  "-": "zoom-out",
  "0": "fit",
  "1": "actual-size",
  t: "tile",
  T: "tile",
  b: "backdrop",
  B: "backdrop",
} as const

export type ViewerAction = (typeof VIEWER_KEYS)[keyof typeof VIEWER_KEYS]

export const viewerAction = (key: string): ViewerAction | null =>
  Object.hasOwn(VIEWER_KEYS, key) ? VIEWER_KEYS[key as keyof typeof VIEWER_KEYS] : null

type PadLike = { axes: readonly number[]; buttons: readonly { pressed: boolean }[] } | null
const DEAD_ZONE = 0.5
const WHEEL_THRESHOLD = 0.6

export function padDirection(pads: readonly PadLike[]): -1 | 0 | 1 {
  for (const pad of pads) {
    if (!pad) continue
    const x = pad.axes[0] ?? 0
    if (x < -DEAD_ZONE || pad.buttons[14]?.pressed) return -1
    if (x > DEAD_ZONE || pad.buttons[15]?.pressed) return 1
  }
  return 0
}

export function useGamepadNavigation(enabled: boolean, repeatMs: number, onStep: (delta: -1 | 1) => void) {
  const step = useRef(onStep)
  useEffect(() => {
    step.current = onStep
  })
  useEffect(() => {
    if (!enabled || typeof navigator.getGamepads !== "function") return
    let frame = 0
    let last: number | null = null
    let lastDir: -1 | 0 | 1 = 0
    const poll = (now: number) => {
      const dir = padDirection(navigator.getGamepads())
      if (dir === 0) {
        last = null
        lastDir = 0
      } else if (last === null || dir !== lastDir || now - last >= repeatMs) {
        last = now
        lastDir = dir
        step.current(dir)
      }
      frame = requestAnimationFrame(poll)
    }
    frame = requestAnimationFrame(poll)
    return () => cancelAnimationFrame(frame)
  }, [enabled, repeatMs])
}

export function wheelDirection(event: { deltaX: number; deltaY: number; ctrlKey?: boolean }): -1 | 0 | 1 {
  if (event.ctrlKey || Math.abs(event.deltaX) <= Math.abs(event.deltaY)) return 0
  return event.deltaX <= -WHEEL_THRESHOLD ? -1 : event.deltaX >= WHEEL_THRESHOLD ? 1 : 0
}

export function useWheelNavigation(repeatMs: number, onStep: (delta: -1 | 1) => void) {
  const last = useRef(Number.NEGATIVE_INFINITY)
  return (event: { deltaX: number; deltaY: number; ctrlKey?: boolean; timeStamp: number }): boolean => {
    const dir = wheelDirection(event)
    if (dir === 0) return false
    if (event.timeStamp - last.current >= repeatMs) {
      last.current = event.timeStamp
      onStep(dir)
    }
    return true
  }
}
