import { cleanup } from "@testing-library/react"
import { afterEach, beforeAll } from "vitest"
import "@testing-library/jest-dom/vitest"
import "@/i18n"

// jsdom lacks these browser APIs used by the shell and Base UI.
if (!window.matchMedia) {
  window.matchMedia = (query: string) =>
    ({
      matches: false,
      media: query,
      onchange: null,
      addEventListener: () => {},
      removeEventListener: () => {},
      addListener: () => {},
      removeListener: () => {},
      dispatchEvent: () => false,
    }) as MediaQueryList
}

if (!globalThis.ResizeObserver) {
  globalThis.ResizeObserver = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
}

// jsdom has no 2D canvas (it logs "Not implemented" and returns null): return null quietly.
// Tests that draw spy on getContext themselves.
HTMLCanvasElement.prototype.getContext = (() => null) as unknown as HTMLCanvasElement["getContext"]

if (!URL.createObjectURL) {
  let n = 0
  URL.createObjectURL = () => `blob:mock/${++n}`
  URL.revokeObjectURL = () => {}
}

// Pre-transform the lazy history grid chunk once up front so tests don't wait on first transform.
beforeAll(async () => {
  await import("@/features/gallery/HistoryGrid")
})

afterEach(() => {
  cleanup()
  localStorage.clear()
  sessionStorage.clear()
  window.history.replaceState(null, "", "/")
})
