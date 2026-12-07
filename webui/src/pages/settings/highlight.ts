/** Search highlighting via CSS Custom Highlight API without mutating React DOM. */
import { type RefObject, useEffect } from "react"

export const HIGHLIGHT_NAME = "remi-settings-search"
type HighlightRegistry = { set: (name: string, highlight: unknown) => void; delete: (name: string) => void }
type HighlightCtor = new (...ranges: Range[]) => unknown

function registry(): { highlights: HighlightRegistry; Highlight: HighlightCtor } | null {
  const g = globalThis as { CSS?: { highlights?: HighlightRegistry }; Highlight?: HighlightCtor }
  return g.CSS?.highlights && g.Highlight ? { highlights: g.CSS.highlights, Highlight: g.Highlight } : null
}

export function findRanges(root: Node, terms: readonly string[]): Range[] {
  const needles = terms.map((t) => t.toLowerCase()).filter(Boolean)
  if (!needles.length) return []
  const ranges: Range[] = []
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode(node) {
      const el = node.parentElement
      if (!el || el.closest("input, textarea, select, script, style, [data-no-highlight], [contenteditable=true]")) return NodeFilter.FILTER_REJECT
      return node.nodeValue?.trim() ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT
    },
  })
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const text = node.nodeValue ?? ""
    const lower = text.toLowerCase()
    if (lower.length !== text.length) continue
    for (const needle of needles) {
      for (let at = lower.indexOf(needle, 0); at !== -1; at = lower.indexOf(needle, at + needle.length)) {
        const r = document.createRange()
        r.setStart(node, at)
        r.setEnd(node, at + needle.length)
        ranges.push(r)
      }
    }
  }
  return ranges
}

export function useSearchHighlight(container: RefObject<HTMLElement | null>, terms: readonly string[]) {
  const sig = terms.join("\u0000")
  useEffect(() => {
    const api = registry()
    const root = container.current
    if (!api || !root) return
    const list = sig ? sig.split("\u0000") : []
    if (!list.length) return void api.highlights.delete(HIGHLIGHT_NAME)
    let frame = 0
    const run = () => { frame = 0; api.highlights.set(HIGHLIGHT_NAME, new api.Highlight(...findRanges(root, list))) }
    run()
    const obs = new MutationObserver(() => { if (!frame) frame = requestAnimationFrame(run) })
    obs.observe(root, { subtree: true, childList: true, characterData: true })
    return () => { obs.disconnect(); if (frame) cancelAnimationFrame(frame); api.highlights.delete(HIGHLIGHT_NAME) }
  }, [container, sig])
}
