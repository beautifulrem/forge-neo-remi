import { useEffect, useState } from "react"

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
