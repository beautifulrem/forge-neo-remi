/**
 * The editor's two-way binding of the document and its values, without
 * Konva (the body is a stub, rasters live in memory): the background
 * follows the value (send-to), a failed load leaves nothing editable and
 * can be retried, uploaded masks load onto the canvas, painted layers are
 * committed to their params.
 */
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import type { ComponentProps } from "react"
import { toast } from "sonner"
import { afterEach, describe, expect, it, vi } from "vitest"
import { activateLocale } from "@/i18n"
import { previewUrlOf } from "@/ui/uploads"
import { getDocument } from "../engine/registry"
import type { ImageEditorProps } from "../types"
import type { EditorBody } from "./EditorBody"
import Editor from "./Editor"

type BodyProps = ComponentProps<typeof EditorBody>

const body = vi.hoisted(() => ({ props: null as null | BodyProps }))

vi.mock("./EditorBody", () => ({
  EditorBody: (props: BodyProps) => {
    body.props = props
    return (
      <div data-testid="body" data-ready={String(props.ready)} data-failed={String(props.loadFailed)} data-retrying={String(props.retrying)} data-busy={String(props.busy)}>
        <button type="button" onClick={props.onRetry}>
          retry
        </button>
      </div>
    )
  },
}))

const W = 8
const H = 6

/**
 * Documents on memory rasters (jsdom has no 2D canvas), uploads to a counter,
 * images by upload id in the URL: "broken" ones fail to load, "flaky" ones
 * fail while `flaky.failing` and wait for `flaky.gate`, "mask-upload" ones
 * are opaque white (an uploaded black-and-white mask: white = masked).
 */
const loads = vi.hoisted(() => ({ calls: [] as string[], flaky: { failing: true, gate: Promise.resolve() } }))
vi.mock("../engine/registry", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../engine/registry")>()
  const { createMemoryRaster, testImage } = await import("@/test/memory-raster")
  const { EditorDocument } = await import("../engine/document")
  const documents = new Map<string, InstanceType<typeof EditorDocument>>()
  let uploads = 0
  return {
    ...actual,
    getDocument: (key: string) => {
      let doc = documents.get(key)
      if (!doc) {
        doc = new EditorDocument({
          createRaster: createMemoryRaster,
          sync: { encode: async (data: Uint8ClampedArray) => new Blob([data.slice()]), upload: async () => `layer-${++uploads}`, delay: 5 },
        })
        documents.set(key, doc)
      }
      return doc
    },
    loadImage: async (url: string) => {
      loads.calls.push(url)
      if (url.includes("broken")) throw new Error("decode failed")
      if (url.includes("flaky")) {
        await loads.flaky.gate
        if (loads.flaky.failing) throw new Error("decode failed")
      }
      // what image.decode() rejects with for a file that is not a picture the browser can read
      if (url.includes("undecodable")) throw new DOMException("The source image cannot be decoded.", "EncodingError")
      if (url.includes("mask-upload")) return testImage(W, H, [255, 255, 255, 255])
      return testImage(W, H, [40, 80, 120, 255])
    },
  }
})

let keySeq = 0

function setup(initial: Partial<ImageEditorProps>) {
  const docKey = `editor-test-${++keySeq}`
  const client = new QueryClient({ defaultOptions: { queries: { enabled: false } } })
  const onLayerChange = vi.fn()
  const onImageChange = vi.fn()
  const props = (over: Partial<ImageEditorProps>): ImageEditorProps => ({ docKey, image: null, onLayerChange, onImageChange, ...initial, ...over })
  const view = render(
    <QueryClientProvider client={client}>
      <Editor {...props({})} />
    </QueryClientProvider>,
  )
  const update = (over: Partial<ImageEditorProps>) =>
    view.rerender(
      <QueryClientProvider client={client}>
        <Editor {...props(over)} />
      </QueryClientProvider>,
    )
  return { doc: getDocument(docKey), update, onLayerChange, onImageChange }
}

const stub = () => screen.getByTestId("body")

afterEach(() => {
  loads.calls = []
  loads.flaky = { failing: true, gate: Promise.resolve() }
  body.props = null
  vi.restoreAllMocks()
})

describe("Editor binding", () => {
  it("loads the background, then an uploaded mask onto it (luminance: white = masked)", async () => {
    const { doc } = setup({ image: "bg-a", layers: { mask_upload: { kind: "mask", value: "mask-upload-1" } }, activeLayer: "mask_upload" })
    expect(stub().dataset.ready).toBe("false")
    await waitFor(() => expect(doc.imageId).toBe("bg-a"))
    expect(stub().dataset.ready).toBe("true")
    await waitFor(() => expect(doc.layer("mask_upload")?.sync.value).toBe("mask-upload-1"))
    const exported = doc.exportLayer("mask_upload")!
    expect(exported.width).toBe(W)
    expect([...exported.data.slice(0, 4)]).toEqual([255, 255, 255, 255])
    // Loaded from its value: nothing to upload again.
    expect(doc.layer("mask_upload")?.sync.pending).toBe(false)
  })

  it("follows a background set from outside (send to inpaint): the old picture's paint goes", async () => {
    const { doc, update } = setup({ image: "bg-a", layers: { mask: { kind: "mask", value: null } }, activeLayer: "mask" })
    await waitFor(() => expect(doc.imageId).toBe("bg-a"))
    doc.polygon("mask", "mask", [0, 0, 4, 0, 4, 4, 0, 4], { color: null, opacity: 1, erase: false })
    expect(doc.isEmpty("mask")).toBe(false)
    update({ image: "bg-sent", layers: { mask: { kind: "mask", value: null } }, activeLayer: "mask" })
    // Until the new picture is in, painting waits (the stub is told the document is not ready).
    expect(stub().dataset.ready).toBe("false")
    await waitFor(() => expect(doc.imageId).toBe("bg-sent"))
    expect(doc.isEmpty("mask")).toBe(true)
    expect(doc.canUndo("mask")).toBe(false)
  })

  it("clears the document when the value's image cannot be loaded, and retries", async () => {
    const { doc, update } = setup({ image: "bg-a", layers: { mask: { kind: "mask", value: null } }, activeLayer: "mask" })
    await waitFor(() => expect(doc.imageId).toBe("bg-a"))
    doc.polygon("mask", "mask", [0, 0, 4, 0, 4, 4, 0, 4], { color: null, opacity: 1, erase: false })
    update({ image: "broken-1", layers: { mask: { kind: "mask", value: null } }, activeLayer: "mask" })
    await waitFor(() => expect(stub().dataset.failed).toBe("true"))
    // The old picture and its mask are not left editable under the new value.
    expect(doc.hasImage).toBe(false)
    expect(doc.imageId).toBeNull()
    expect(stub().dataset.busy).toBe("false")
    expect(stub().dataset.ready).toBe("false")
    const before = loads.calls.length
    fireEvent.click(screen.getByRole("button", { name: "retry" }))
    await waitFor(() => expect(loads.calls.length).toBe(before + 1))
    await waitFor(() => expect(stub().dataset.failed).toBe("true"))
  })

  // Retry dropped the failure at once: the editor showed an empty, busy stage instead, and the
  // Retry that held the focus went with it until the load failed again.
  it("keeps a failed image's failure up while its retry loads it, then shows the image", async () => {
    loads.flaky = { failing: true, gate: Promise.resolve() }
    const { doc } = setup({ image: "flaky-1", layers: { mask: { kind: "mask", value: null } }, activeLayer: "mask" })
    await waitFor(() => expect(stub().dataset.failed).toBe("true"))
    expect(stub().dataset.retrying).toBe("false")
    let release = () => {}
    loads.flaky = { failing: false, gate: new Promise<void>((resolve) => (release = resolve)) }
    const before = loads.calls.length
    fireEvent.click(screen.getByRole("button", { name: "retry" }))
    await waitFor(() => expect(loads.calls.length).toBe(before + 1))
    expect(stub().dataset.failed).toBe("true")
    expect(stub().dataset.retrying).toBe("true")
    expect(stub().dataset.busy).toBe("false")
    await act(async () => release())
    await waitFor(() => expect(doc.imageId).toBe("flaky-1"))
    expect(stub().dataset.failed).toBe("false")
    expect(stub().dataset.retrying).toBe("false")
  })

  it("commits painted layers to their params", async () => {
    const { doc, onLayerChange } = setup({ image: "bg-a", layers: { sketch: { kind: "sketch", value: null } }, activeLayer: "sketch" })
    await waitFor(() => expect(doc.imageId).toBe("bg-a"))
    act(() => doc.polygon("sketch", "sketch", [0, 0, 4, 0, 4, 4, 0, 4], { color: [255, 0, 0], opacity: 1, erase: false }))
    await act(() => doc.flush())
    expect(onLayerChange).toHaveBeenCalledWith("sketch", "layer-1")
  })

  it("takes a layer cleared from outside", async () => {
    const { doc, update } = setup({ image: "bg-a", layers: { mask: { kind: "mask", value: "mask-upload-2" } }, activeLayer: "mask" })
    await waitFor(() => expect(doc.layer("mask")?.sync.value).toBe("mask-upload-2"))
    update({ image: "bg-a", layers: { mask: { kind: "mask", value: null } }, activeLayer: "mask" })
    await waitFor(() => expect(doc.isEmpty("mask")).toBe(true))
    expect(doc.layer("mask")?.sync.value).toBeNull()
  })

  // A picture the browser could not decode toasted its English DOMException message ("The source
  // image cannot be decoded.") in every language.
  it("says an image that cannot be decoded in the UI language", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response("{}", { headers: { "Content-Type": "application/json" } }))
    const failed = vi.spyOn(toast, "error")
    await act(() => activateLocale("zh_CN"))
    try {
      setup({ image: "undecodable-1", layers: { mask: { kind: "mask", value: null } }, activeLayer: "mask" })
      await waitFor(() => expect(failed).toHaveBeenCalledWith("无法加载图像", { description: "无法读取该图像。" }))
    } finally {
      await act(() => activateLocale("en"))
    }
  })

  it("releases the uploaded background preview when decoding the uploaded image fails", async () => {
    const revoked: string[] = []
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ id: "broken-bg-upload" }), { headers: { "Content-Type": "application/json" } }),
    )
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:broken-bg-upload")
    vi.spyOn(URL, "revokeObjectURL").mockImplementation((url) => void revoked.push(url))
    const failed = vi.spyOn(toast, "error").mockImplementation(() => "" as never)

    const { onImageChange } = setup({ image: null })
    const file = new File([new Uint8Array([1])], "broken.png", { type: "image/png" })
    act(() => body.props!.onFiles([file]))

    await waitFor(() => expect(revoked).toContain("blob:broken-bg-upload"))
    expect(previewUrlOf("broken-bg-upload")).toBeUndefined()
    expect(onImageChange).not.toHaveBeenCalled()
    expect(failed).toHaveBeenCalled()
  })

  it("keeps the newer preview when the same upload supersedes a pending decode", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async () => Response.json({ id: "same-bg" }))
    vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:flaky-shared")
    const revoke = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {})
    let finish = () => {}
    loads.flaky = { failing: false, gate: new Promise<void>((resolve) => (finish = resolve)) }
    const { onImageChange } = setup({ image: null })
    const file = new File([new Uint8Array([1])], "a.png", { type: "image/png" })
    act(() => body.props!.onFiles([file]))
    await waitFor(() => expect(loads.calls).toHaveLength(1))
    act(() => body.props!.onFiles([file]))
    await waitFor(() => expect(loads.calls).toHaveLength(2))
    await act(async () => finish())
    await waitFor(() => expect(onImageChange).toHaveBeenCalledTimes(1))
    expect(revoke).not.toHaveBeenCalledWith("blob:flaky-shared")
    expect(previewUrlOf("same-bg")).toBe("blob:flaky-shared")
  })

  it("ignores a stale server reply for the same id after the newer upload committed", async () => {
    let resolveFirst = (_response: Response) => {}
    const pending = new Promise<Response>((resolve) => (resolveFirst = resolve))
    const response = () => Response.json({ id: "late-bg" })
    const post = vi.spyOn(globalThis, "fetch").mockReturnValueOnce(pending).mockResolvedValueOnce(response())
    vi.spyOn(URL, "createObjectURL").mockReturnValueOnce("blob:newer").mockReturnValueOnce("blob:stale")
    const revoke = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {})
    const { onImageChange } = setup({ image: null })
    const file = new File([new Uint8Array([1])], "b.png", { type: "image/png" })
    act(() => body.props!.onFiles([file]))
    await waitFor(() => expect(post).toHaveBeenCalledTimes(1))
    act(() => body.props!.onFiles([file]))
    await waitFor(() => expect(onImageChange).toHaveBeenCalledTimes(1))
    await act(async () => resolveFirst(response()))
    await waitFor(() => expect(stub()).toHaveAttribute("data-busy", "false"))
    expect(revoke).not.toHaveBeenCalledWith("blob:newer")
    expect(previewUrlOf("late-bg")).toBe("blob:newer")
  })

  it("releases a superseded background upload when a newer upload replaces it", async () => {
    const revoked: string[] = []
    let uploadIdx = 0
    vi.spyOn(globalThis, "fetch").mockImplementation(async () => {
      const id = ++uploadIdx === 1 ? "flaky-first" : "second-bg"
      return new Response(JSON.stringify({ id }), { headers: { "Content-Type": "application/json" } })
    })
    vi.spyOn(URL, "createObjectURL").mockImplementation(() => (uploadIdx === 1 ? "blob:flaky-first" : "blob:second-bg"))
    vi.spyOn(URL, "revokeObjectURL").mockImplementation((url) => void revoked.push(url))

    let releaseFirst = () => {}
    loads.flaky = { failing: false, gate: new Promise<void>((resolve) => (releaseFirst = resolve)) }

    const { doc, onImageChange } = setup({ image: null })
    const fileA = new File([new Uint8Array([1])], "a.png", { type: "image/png" })
    const fileB = new File([new Uint8Array([2])], "b.png", { type: "image/png" })

    act(() => body.props!.onFiles([fileA]))
    await waitFor(() => expect(loads.calls).toContain("blob:flaky-first"))

    // Supersede the first upload before its image load finishes.
    act(() => body.props!.onFiles([fileB]))
    await waitFor(() => expect(doc.imageId).toBe("second-bg"))
    expect(onImageChange).toHaveBeenCalledWith({ id: "second-bg", width: W, height: H })

    await act(async () => releaseFirst())
    await waitFor(() => expect(revoked).toContain("blob:flaky-first"))
    expect(previewUrlOf("flaky-first")).toBeUndefined()
    expect(previewUrlOf("second-bg")).toBe("blob:second-bg")
  })
})
