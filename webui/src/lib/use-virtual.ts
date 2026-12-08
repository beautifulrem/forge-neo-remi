/** Shared TanStack Virtual helpers: scroll-root margin discovery, infinite-tail loading, and key-driven remeasurement. */
import { type RefObject, useEffect, useLayoutEffect, useRef, useState } from "react"

function findScrollRoot(el: HTMLElement): HTMLElement {
  const marked = el.closest<HTMLElement>("[data-scroll-root]")
  if (marked) return marked
  for (let node = el.parentElement; node; node = node.parentElement) {
    const { overflowY } = getComputedStyle(node)
    if (overflowY === "auto" || overflowY === "scroll") return node
  }
  return (document.scrollingElement as HTMLElement | null) ?? document.documentElement
}

/** Tracks the enclosing `[data-scroll-root]` (or nearest scrollable ancestor / document) and the vertical offset of `listRef`. */
export function useScrollMargin(listRef: RefObject<HTMLElement | null>, resetKey?: unknown) {
  const [scrollRoot, setScrollRoot] = useState<HTMLElement | null>(null)
  const [margin, setMargin] = useState(0)

  useLayoutEffect(() => {
    const el = listRef.current
    if (!el) return
    const root = findScrollRoot(el)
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

/** Calls `onLoadMore` when the last rendered virtual index approaches the end of `loadedCount`. */
export function useNearEnd(
  lastIndex: number,
  loadedCount: number,
  { hasMore, loading, failed = false, onLoadMore, threshold = 3 }: { hasMore?: boolean; loading?: boolean; failed?: boolean; onLoadMore?: () => void; threshold?: number },
) {
  useEffect(() => {
    if (onLoadMore && hasMore && !loading && !failed && lastIndex >= loadedCount - threshold) onLoadMore()
  }, [lastIndex, loadedCount, hasMore, loading, failed, onLoadMore, threshold])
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
