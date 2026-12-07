/** Shared keyboard predicates and roving/grid/slider index navigation helpers. */

/** Whether a key event comes from an editable text control (global shortcuts stay out of typing). */
export function isTyping(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false
  if (target.isContentEditable) return true
  if (target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement) return true
  if (target instanceof HTMLInputElement) return !["button", "checkbox", "radio", "range", "color", "file", "submit", "reset"].includes(target.type)
  return Boolean(target.closest("[contenteditable=true], .cm-editor"))
}

/** Next index for a 1D vertical/horizontal roving list (`null` if `key` is not a navigation key). */
export function rovingIndex(key: string, index: number, count: number, axis: "vertical" | "horizontal" = "vertical", wrap = false): number | null {
  if (count <= 0) return null
  const prev = axis === "horizontal" ? "ArrowLeft" : "ArrowUp"
  const next = axis === "horizontal" ? "ArrowRight" : "ArrowDown"
  if (key === Home) return 0
  if (key === End) return count - 1
  if (key === prev) return wrap ? (index - 1 + count) % count : Math.max(0, index - 1)
  if (key === next) return wrap ? (index + 1) % count : Math.min(count - 1, index + 1)
  return null
}

const Home = "Home"
const End = "End"

/** Next index for a 2D grid (`null` if `key` is not a grid navigation key). */
export function gridNavIndex(key: string, index: number, count: number, columns: number): number | null {
  if (count <= 0) return null
  const cols = Math.max(1, columns)
  switch (key) {
    case "ArrowRight": return Math.min(count - 1, index + 1)
    case "ArrowLeft": return Math.max(0, index - 1)
    case "ArrowDown": return Math.min(count - 1, index + cols)
    case "ArrowUp": return Math.max(0, index - cols)
    case Home: return 0
    case End: return count - 1
    default: return null
  }
}

/** Numeric delta for slider/range keyboard keys (`null` if unhandled). */
export function sliderKeyDelta(key: string, step: number, pageStep = step * 10): number | null {
  switch (key) {
    case "ArrowRight":
    case "ArrowUp": return step
    case "ArrowLeft":
    case "ArrowDown": return -step
    case "PageUp": return pageStep
    case "PageDown": return -pageStep
    default: return null
  }
}
