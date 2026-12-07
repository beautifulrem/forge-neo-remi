/** Shared TanStack Virtual helpers: scroll-root margin discovery and key-driven remeasurement. */
import { type RefObject, useEffect, useLayoutEffect, useRef, useState } from "react"

/** Tracks the enclosing `[data-scroll-root]` and the vertical offset of `listRef` inside it. */
export function useScrollMargin(listRef: RefObject<HTMLElement | null>) {
  const [scrollRoot, setScrollRoot] = useState<HTMLElement | null>(null)
  const [margin, setMargin] = useState(0)

  useLayoutEffect(() => {
    const el = listRef.current
    if (!el) return
    const root = el.closest<HTMLElement>("[data-scroll-root]")
    setScrollRoot(root)
    const measure = () => {
      if (!root || !listRef.current) return
      setMargin(Math.max(0, listRef.current.getBoundingClientRect().top - root.getBoundingClientRect().top + root.scrollTop))
    }
    measure()
    if (!root || typeof ResizeObserver === "undefined") return
    const ro = new ResizeObserver(measure)
    ro.observe(root)
    if (el.parentElement) ro.observe(el.parentElement)
    return () => ro.disconnect()
  }, [listRef])

  return { scrollRoot, margin }
}

/** Calls `virtualizer.measure()` whenever the layout `signature` changes. */
export function useRemeasure(virtualizer: { measure: () => void }, signature: string | number) {
  const measured = useRef(signature)
  useEffect(() => {
    if (measured.current === signature) return
    measured.current = signature
    virtualizer.measure()
  }, [signature, virtualizer])
}
