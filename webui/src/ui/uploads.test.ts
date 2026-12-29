import { act, renderHook } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import * as toasts from "@/lib/toast"
import { createFormStore } from "./form-store"
import {
  describeFile,
  hasUploadEntry,
  markUploadAlpha,
  MAX_METADATA_ENTRIES,
  MAX_PREVIEWS,
  previewUrlOf,
  releaseUpload,
  rememberImageSize,
  uploadCacheSize,
  uploadFile,
  useUploader,
  useUploadInfo,
} from "./uploads"

let n = 0
function mockUploads() {
  vi.spyOn(globalThis, "fetch").mockImplementation(
    async () => new Response(JSON.stringify({ id: `up-${++n}` }), { headers: { "Content-Type": "application/json" } }),
  )
  const revoked: string[] = []
  vi.spyOn(URL, "createObjectURL").mockImplementation(() => `blob:t/${n}`)
  vi.spyOn(URL, "revokeObjectURL").mockImplementation((url) => void revoked.push(url))
  return revoked
}

const image = () => new File([new Uint8Array([1])], "a.png", { type: "image/png" })
const flush = () => new Promise((resolve) => setTimeout(resolve, 0))

describe("upload previews", () => {
  afterEach(() => vi.restoreAllMocks())

  it("revoke a released id only once no form references it", async () => {
    const revoked = mockUploads()
    const store = createFormStore("uploads", { persistDrafts: false })
    const a = await uploadFile(image())
    const b = await uploadFile(image())
    store.setState({ values: { core: { img: a.id, list: [b.id] } } })

    releaseUpload(b.id)
    await flush()
    expect(revoked).toEqual([]) // still in the list
    expect(previewUrlOf(b.id)).toBe(b.url)

    store.setState({ values: { core: { img: null, list: [] } } })
    releaseUpload(a.id)
    await flush()
    expect(revoked).toEqual([a.url])
    expect(previewUrlOf(a.id)).toBeUndefined()
  })

  it("keep at most MAX_PREVIEWS object URLs", async () => {
    const revoked = mockUploads()
    const store = createFormStore("uploads-cap", { persistDrafts: false })
    const ids: string[] = []
    for (let i = 0; i < MAX_PREVIEWS + 3; i++) {
      ids.push((await uploadFile(image())).id)
      store.setState({ values: { core: { list: [...ids] } } })
    }
    // Every id is referenced, so only the cap evicts the oldest ones.
    expect(ids.filter((id) => previewUrlOf(id))).toHaveLength(MAX_PREVIEWS)
    expect(revoked.length).toBeGreaterThanOrEqual(3)
    expect(previewUrlOf(ids.at(-1)!)).toBeDefined()
    store.setState({ values: { core: { list: [] } } })
  })

  it("shares one live preview when two uploads finish before a form references their id", async () => {
    const create = vi.spyOn(URL, "createObjectURL").mockReturnValueOnce("blob:first").mockReturnValueOnce("blob:second")
    const revoke = vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {})
    vi.spyOn(globalThis, "fetch").mockImplementation(async () => Response.json({ id: "same-content" }))
    const [a, b] = await Promise.all([uploadFile(image()), uploadFile(image())])
    expect(a.url).toBe(b.url)
    expect(create).toHaveBeenCalledTimes(1)
    expect(revoke).not.toHaveBeenCalledWith(a.url)
    releaseUpload(a.id)
    await flush()
    expect(revoke).toHaveBeenCalledWith(a.url)
  })

  it("revokes overwritten blob URLs across 65 deduplicated re-upload cycles", async () => {
    const created = new Set<string>()
    const revoked = new Set<string>()
    let seq = 0
    vi.spyOn(globalThis, "fetch").mockImplementation(
      async () => new Response(JSON.stringify({ id: "up-dedup" }), { headers: { "Content-Type": "application/json" } }),
    )
    vi.spyOn(URL, "createObjectURL").mockImplementation(() => {
      const url = `blob:dedup/${++seq}`
      created.add(url)
      return url
    })
    vi.spyOn(URL, "revokeObjectURL").mockImplementation((url) => void revoked.add(url))

    for (let i = 0; i < 65; i++) {
      await uploadFile(image())
    }
    const unrevoked = () => [...created].filter((url) => !revoked.has(url))
    // Only the latest preview URL should still be alive before release.
    expect(unrevoked()).toHaveLength(1)

    releaseUpload("up-dedup")
    await flush()
    expect(unrevoked()).toHaveLength(0)
    expect(previewUrlOf("up-dedup")).toBeUndefined()
  })

  it("preserves a referenced deduplicated preview URL across forms and leaks 0 URLs after release", async () => {
    const created = new Set<string>()
    const revoked = new Set<string>()
    let seq = 0
    vi.spyOn(globalThis, "fetch").mockImplementation(
      async () => new Response(JSON.stringify({ id: "up-shared" }), { headers: { "Content-Type": "application/json" } }),
    )
    vi.spyOn(URL, "createObjectURL").mockImplementation(() => {
      const url = `blob:shared/${++seq}`
      created.add(url)
      return url
    })
    vi.spyOn(URL, "revokeObjectURL").mockImplementation((url) => void revoked.add(url))

    const formA = createFormStore("uploads-shared-a", { persistDrafts: false })
    const formB = createFormStore("uploads-shared-b", { persistDrafts: false })
    const first = await uploadFile(image())
    formA.setState({ values: { core: { img: first.id } } })

    for (let i = 0; i < 65; i++) {
      const next = await uploadFile(image())
      formB.setState({ values: { core: { img: next.id } } })
    }
    const unrevoked = () => [...created].filter((url) => !revoked.has(url))
    // Form A's active blob URL was never revoked out from under it, and no extra URLs were leaked.
    expect(revoked.has(first.url!)).toBe(false)
    expect(created.size).toBe(1)
    expect(previewUrlOf(first.id)).toBe(first.url)

    formB.setState({ values: { core: { img: null } } })
    releaseUpload(first.id)
    await flush()
    expect(revoked.has(first.url!)).toBe(false) // formA still holds it

    formA.setState({ values: { core: { img: null } } })
    releaseUpload(first.id)
    await flush()
    expect(unrevoked()).toHaveLength(0)
    expect(previewUrlOf(first.id)).toBeUndefined()
  })

  it("keeps a fresh non-image upload until the form can store its ID when all older entries are referenced", async () => {
    mockUploads()
    const store = createFormStore("uploads-meta-pinned", { persistDrafts: false })
    const ids = Array.from({ length: MAX_METADATA_ENTRIES }, (_, i) => `busy-${i}`)
    store.setState({ values: { core: { files: ids } } })
    try {
      for (const id of ids) describeFile(id, { width: 64, height: 64 })
      const uploaded = await uploadFile(new File(["test"], "list.txt", { type: "text/plain" }))
      expect(hasUploadEntry(uploaded.id)).toBe(true)
      expect(ids.every(hasUploadEntry)).toBe(true)
      store.setState({ values: {} })
      releaseUpload(uploaded.id)
      await flush()
      expect(uploadCacheSize()).toBeLessThanOrEqual(MAX_METADATA_ENTRIES)
    } finally {
      store.setState({ values: {} })
    }
  })

  it("sweeps stale unreferenced previews after a failed batch", async () => {
    const revoked = mockUploads()
    const old = await uploadFile(image())
    const { result } = renderHook(() => useUploader())
    vi.spyOn(Date, "now").mockReturnValue(Date.now() + 11_000)
    vi.spyOn(toasts, "showToast").mockImplementation(() => {})
    vi.mocked(fetch).mockResolvedValueOnce(new Response(null, { status: 413 }))
    await act(async () => {
      expect(await result.current.upload([image()])).toEqual([])
    })
    await flush()
    expect(previewUrlOf(old.id)).toBeUndefined()
    expect(revoked.filter((url) => url === old.url)).toHaveLength(1)
  })

  it("releases a discarded replacement as soon as its upload batch settles", async () => {
    const revoked = mockUploads()
    const { result } = renderHook(() => useUploader())
    let id = ""
    let url: string | undefined
    await act(async () => {
      const [upload] = await result.current.upload([image()])
      id = upload!.id
      url = upload!.url
      // The old entry disappeared while the replacement was uploading.
      releaseUpload(id)
    })
    await flush()
    expect(previewUrlOf(id)).toBeUndefined()
    expect(revoked.filter((value) => value === url)).toHaveLength(1)
  })

  it("keeps alpha and file names through the commit of a batch larger than the cache", async () => {
    mockUploads()
    let seq = 0
    vi.mocked(fetch).mockImplementation(async () => Response.json({ id: `rgba-${++seq}`, has_alpha: true }))
    const store = createFormStore("uploads-batch", { persistDrafts: false })
    const { result } = renderHook(() => useUploader())
    const files = Array.from({ length: MAX_METADATA_ENTRIES + 1 }, image)
    const ids: string[] = []
    try {
      await act(async () => {
        const uploads = await result.current.upload(files)
        ids.push(...uploads.map((item) => item.id))
        store.setState({ values: { core: { list: ids } } })
      })
      await flush()
      expect(ids).toHaveLength(files.length)
      expect(ids.filter(previewUrlOf)).toHaveLength(MAX_PREVIEWS)
      const first = renderHook(() => useUploadInfo(ids[0]))
      expect(first.result.current).toMatchObject({ name: "a.png", hasAlpha: true })
      expect(ids.every(hasUploadEntry)).toBe(true)
      first.unmount()
    } finally {
      store.setState({ values: {} })
      for (const id of ids) releaseUpload(id)
      await flush()
    }
    expect(uploadCacheSize()).toBeLessThanOrEqual(MAX_METADATA_ENTRIES)
  })

  it("bounds unreferenced metadata entries while keeping referenced and live-preview entries", async () => {
    mockUploads()
    const store = createFormStore("uploads-meta-cap", { persistDrafts: false })

    // Keep one form-referenced metadata-only entry and one live preview entry.
    describeFile("ref-meta", { width: 512, height: 512 })
    store.setState({ values: { core: { img: "ref-meta" } } })
    const live = await uploadFile(image())
    store.setState({ values: { core: { img: "ref-meta", live: live.id } } })

    // Flood metadata writers beyond MAX_METADATA_ENTRIES.
    for (let i = 0; i < MAX_METADATA_ENTRIES + 40; i++) {
      describeFile(`desc-${i}`, { width: 640, height: 480 })
      rememberImageSize(`size-${i}`, { width: 320, height: 240 })
      markUploadAlpha(`alpha-${i}`, true)
    }
    expect(uploadCacheSize()).toBeLessThanOrEqual(MAX_METADATA_ENTRIES)
    expect(hasUploadEntry("ref-meta")).toBe(true)
    expect(hasUploadEntry(live.id)).toBe(true)
    expect(previewUrlOf(live.id)).toBe(live.url)
    expect(hasUploadEntry("desc-0")).toBe(false)

    // Repeated uploadFile + releaseUpload cycles also stay bounded.
    for (let i = 0; i < MAX_METADATA_ENTRIES + 20; i++) {
      const uploaded = await uploadFile(image())
      releaseUpload(uploaded.id)
      await flush()
    }
    expect(uploadCacheSize()).toBeLessThanOrEqual(MAX_METADATA_ENTRIES)
    expect(hasUploadEntry("ref-meta")).toBe(true)
    expect(previewUrlOf(live.id)).toBe(live.url)

    store.setState({ values: { core: { img: null, live: null } } })
    releaseUpload(live.id)
    await flush()
  })
})

describe("upload failures", () => {
  afterEach(() => vi.restoreAllMocks())

  it("explain a refused upload by its status, in the UI language", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async () => new Response(JSON.stringify({ detail: "Request body exceeds 50 MB" }), { status: 413, headers: { "Content-Type": "application/json" } }))
    const toast = vi.spyOn(toasts, "showToast").mockImplementation(() => {})
    const { result } = renderHook(() => useUploader())
    expect(await result.current.upload([image()])).toEqual([])
    expect(toast).toHaveBeenCalledWith("error", "Upload failed", "The file is too large.")
  })
})
