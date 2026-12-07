import { useCallback, useSyncExternalStore } from "react"

type MediaEntry = {
  fn: typeof window.matchMedia
  mql: MediaQueryList
  listeners: Set<() => void>
  handleChange: () => void
}

const mediaEntries = new Map<string, MediaEntry>()

function subscribeMedia(query: string, onChange: () => void): () => void {
  const fn = window.matchMedia
  let entry = mediaEntries.get(query)
  if (!entry || entry.fn !== fn) {
    const mql = fn.call(window, query)
    const listeners = new Set<() => void>()
    const handleChange = () => {
      for (const listener of listeners) listener()
    }
    entry = { fn, mql, listeners, handleChange }
    mediaEntries.set(query, entry)
  }
  if (entry.listeners.size === 0) entry.mql.addEventListener("change", entry.handleChange)
  entry.listeners.add(onChange)
  return () => {
    entry.listeners.delete(onChange)
    if (entry.listeners.size === 0) {
      entry.mql.removeEventListener("change", entry.handleChange)
      if (mediaEntries.get(query) === entry) mediaEntries.delete(query)
    }
  }
}

function getMediaSnapshot(query: string): boolean {
  const entry = mediaEntries.get(query)
  if (entry && entry.fn === window.matchMedia) return entry.mql.matches
  return window.matchMedia(query).matches
}

/** Live `matchMedia` result (shares one `MediaQueryList` listener per query). */
export function useMediaQuery(query: string): boolean {
  const subscribe = useCallback((onChange: () => void) => subscribeMedia(query, onChange), [query])
  const getSnapshot = useCallback(() => getMediaSnapshot(query), [query])
  return useSyncExternalStore(subscribe, getSnapshot, () => false)
}

/** No mouse or trackpad (a phone or tablet): the CSS variant `touch-only` (index.css) is the same test. */
export const TOUCH_ONLY_QUERY = "not (any-pointer: fine)"

/** Whether keyboard shortcut hints are worth showing (false on touch-only devices). */
export const useKeyboardHints = () => !useMediaQuery(TOUCH_ONLY_QUERY)

/** Tailwind's `md` breakpoint and up. */
export const useIsDesktop = () => useMediaQuery("(min-width: 48rem)")
