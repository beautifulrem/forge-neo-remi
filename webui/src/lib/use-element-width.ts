import { useEffect, useLayoutEffect, useState } from "react"

/** Tracks `Math.max(0, element.clientWidth - inset)` via `ResizeObserver` (`0` while unmounted). */
export function useElementWidth(element: HTMLElement | null, inset = 0): number {
  const [width, setWidth] = useState(0)
  useEffect(() => {
    if (!element) return
    const update = () => setWidth(Math.max(0, element.clientWidth - inset))
    update()
    const observer = new ResizeObserver(update)
    observer.observe(element)
    return () => observer.disconnect()
  }, [element, inset])
  return width
}

/** Tracks `{ width, height }` of `element` via `ResizeObserver` before paint (`0 × 0` while unmounted). */
export function useElementSize(element: HTMLElement | null): { width: number; height: number } {
  const [size, setSize] = useState({ width: 0, height: 0 })
  useLayoutEffect(() => {
    if (!element) return
    const update = () =>
      setSize((old) =>
        old.width === element.clientWidth && old.height === element.clientHeight
          ? old
          : { width: element.clientWidth, height: element.clientHeight },
      )
    update()
    const observer = new ResizeObserver(update)
    observer.observe(element)
    return () => observer.disconnect()
  }, [element])
  return size
}
