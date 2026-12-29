import { Blob as NodeBlob, File as NodeFile } from "node:buffer"
import { createRequire } from "node:module"
import { cleanup } from "@testing-library/react"
import { afterEach, beforeAll } from "vitest"
import "@testing-library/jest-dom/vitest"
import "@/i18n"

// Keep a deterministic default viewport (`matches: false`) across jsdom versions;
// tests that need specific media queries spy on `window.matchMedia` themselves.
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

if (!globalThis.ResizeObserver) {
  globalThis.ResizeObserver = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
}

// jsdom 31.3+ implements pointer capture and throws NotFoundError on synthetic fireEvent.pointerDown.
Element.prototype.setPointerCapture = () => {}
Element.prototype.releasePointerCapture = () => {}

// jsdom has no 2D canvas (it logs "Not implemented" and returns null): return null quietly.
// Tests that draw spy on getContext themselves.
HTMLCanvasElement.prototype.getContext = (() => null) as unknown as HTMLCanvasElement["getContext"]

// jsdom 31.3 moved `implForWrapper` from `jsdom/lib/generated/idl/utils.js` to
// `jsdom/lib/generated/idl/webidl2js-internals.js`, which Vitest 5.1.2's Blob/FormData bridge
// does not resolve yet. Convert jsdom Blobs/FormData to Node equivalents before passing them
// into Vitest's `Request` and `URL.createObjectURL`.
const jsdomBlobImpl = (() => {
  try {
    const req = createRequire(import.meta.url)
    const mod = req("jsdom/lib/generated/idl/webidl2js-internals.js") as {
      implForWrapper?: (wrapper: unknown) => { _bytes?: Uint8Array<ArrayBuffer>; _buffer?: Uint8Array<ArrayBuffer> } | null
    }
    return typeof mod.implForWrapper === "function" ? mod.implForWrapper : null
  } catch {
    return null
  }
})()

if (jsdomBlobImpl) {
  const NodeFormData = (
    await new Response("", { headers: { "content-type": "application/x-www-form-urlencoded" } }).formData()
  ).constructor as typeof FormData

  const toNodeBlob = (blob: Blob) => {
    const impl = jsdomBlobImpl(blob)
    const bytes = impl?._bytes ?? impl?._buffer
    if (!bytes) return blob
    return blob instanceof window.File
      ? new NodeFile([bytes], blob.name, { type: blob.type, lastModified: blob.lastModified })
      : new NodeBlob([bytes], { type: blob.type })
  }

  const OrigRequest = globalThis.Request
  globalThis.Request = class CompatRequest extends OrigRequest {
    constructor(input: RequestInfo | URL, init?: RequestInit) {
      if (init?.body instanceof window.FormData) {
        const form = new NodeFormData()
        init.body.forEach((value, key) => {
          form.append(key, value instanceof window.Blob ? (toNodeBlob(value) as unknown as Blob) : value)
        })
        super(input, { ...init, body: form })
      } else if (init?.body instanceof window.Blob) {
        super(input, { ...init, body: toNodeBlob(init.body) as unknown as BodyInit })
      } else {
        super(input, init)
      }
    }
  }

  if (URL.createObjectURL) {
    const origCreateObjectURL = URL.createObjectURL.bind(URL)
    URL.createObjectURL = (obj: Blob | MediaSource) =>
      origCreateObjectURL(obj instanceof window.Blob ? (toNodeBlob(obj) as unknown as Blob) : obj)
  }
}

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
