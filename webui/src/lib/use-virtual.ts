/** Shared TanStack Virtual helpers: scroll-root margin discovery and key-driven remeasurement. */
import { type RefObject, useEffect, useLayoutEffect, useRef, useState } from "react"

/** Tracks the enclosing `[data-scroll-root]` (or document scroller) and the vertical offset of `listRef`. */
export function useScrollMargin(listRef: RefObject<HTMLElement | null>, resetKey?: unknown) {
  const [scrollRoot, setScrollRoot] = useState<HTMLElement | null>(null)
  const [margin, setMargin] = useState(0)

  useLayoutEffect(() => {
    const el = listRef.current
    if (!el) return
    const root = el.closest<HTMLElement>("[data-scroll-root]") ?? (document.scrollingElement as HTMLElement | null) ?? document.documentElement
    setScrollRoot(root)
    const measure = () => setMargin(Math.max(0, Math.round(el.getBoundingClientRect().top - root.getBoundingClientRect().top + root.scrollTop)))
    measure()
    if (typeof ResizeObserver === "undefined") return
    const obs = new ResizeObserver(measure)
    obs.observe(root)
    if (root.firstElementChild) obs.observe(root.firstElementChild)
    return () => obs.disconnect()
  }, [listRef, resetKey])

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
