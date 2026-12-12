import { InfiniteQueryObserver } from "@tanstack/react-query"
import { afterEach, describe, expect, it, vi } from "vitest"
import { api } from "@/api/endpoints"
import { queryClient } from "@/api/queries"
import type { GalleryItem, GalleryQuery, Page } from "@/api/types"
import { applyStars, batches, boardKeys, galleryKeys, MAX_BATCH, onNewOutputs, onOutputsChanged, queueNewOutputs, resetGalleryForSnapshot } from "./cache"
import { downloadZip, galleryListQuery, removeOutputs, starOutputs } from "./queries"
import { type RecordedRequest, recordApiFetch } from "@/test/fetch-recorder"

vi.mock("@/features/gallery/files", () => ({ downloadFile: vi.fn(), copyText: vi.fn() }))

const item = (id: string, extra: Partial<GalleryItem> = {}): GalleryItem => ({
  id,
  name: `${id}.png`,
  width: 64,
  height: 64,
  size: 1,
  mime: "image/png",
  created_at: "2026-10-15T08:00:00Z",
  category: "txt2img",
  model: null,
  starred: false,
  infotext: null,
  ...extra,
})

const mockFetch = (answer: (call: RecordedRequest) => unknown = () => ({ count: 1 })) =>
  recordApiFetch((call) => {
    const data = answer(call)
    return data instanceof Response ? data : { body: data ?? {} }
  })

function seed(query: GalleryQuery, pages: GalleryItem[][], total: number) {
  queryClient.setQueryData(galleryKeys.list(query), {
    pages: pages.map((items, index) => ({ items, next_cursor: index < pages.length - 1 ? `c${index}` : null, total: index === 0 ? total : null })),
    pageParams: pages.map((_, index) => (index === 0 ? null : `c${index - 1}`)),
  })
}

const cached = (query: GalleryQuery) =>
  queryClient.getQueryData<{ pages: { items: GalleryItem[]; total?: number | null; next_cursor?: string | null }[]; pageParams: unknown[] }>(galleryKeys.list(query))!

const ids = (count: number, prefix = "i") => Array.from({ length: count }, (_, index) => `${prefix}${index}`)

afterEach(() => {
  vi.useRealTimers()
  vi.restoreAllMocks()
  queryClient.clear()
})

describe("gallery batches", () => {
  it("splits ids into requests the server takes", () => {
    expect(batches(ids(4500)).map((batch) => batch.length)).toEqual([2000, 2000, 500])
    expect(batches([])).toEqual([])
  })

  it("stars more than 2000 images in batches, patching the pages without refetching them", async () => {
    const query: GalleryQuery = { sort: "newest" }
    seed(query, [[item("i0"), item("i1")], [item("i2")]], 3)
    const calls = mockFetch()
    await starOutputs(ids(4500), true)
    const stars = calls.filter((call) => call.path === "/gallery/star")
    expect(stars.map((call) => (call.body as { ids: string[] }).ids.length)).toEqual([2000, 2000, 500])
    expect(cached(query).pages.flatMap((page) => page.items.map((entry) => entry.starred))).toEqual([true, true, true])
    expect(calls.some((call) => call.path === "/gallery")).toBe(false)

    // The server's echo of this change needs no refresh either.
    calls.length = 0
    await onOutputsChanged(ids(200).slice(0, 199))
    expect(calls.filter((call) => call.path.startsWith("/gallery/i"))).toEqual([])
  })

  it("an unstarred image leaves a starred-only list", async () => {
    const query: GalleryQuery = { sort: "newest", starred: true }
    seed(query, [[item("a", { starred: true }), item("b", { starred: true })]], 2)
    mockFetch()
    await starOutputs(["a"], false)
    expect(cached(query).pages[0]!.items.map((entry) => entry.id)).toEqual(["b"])
    expect(cached(query).pages[0]!.total).toBe(1)
  })

  it("removes more than 2000 images in batches, drops them from the pages, and invalidates boards", async () => {
    const query: GalleryQuery = { sort: "newest" }
    seed(query, [[item("i0"), item("keep")], [item("i2001")]], 3)
    queryClient.setQueryData(boardKeys.all, [{ id: "b1", name: "Heroes", description: "", item_count: 2, cover_file_id: "i0", created_at: "", updated_at: "" }])
    const calls = mockFetch((call) => ({ count: (call.body as { ids?: string[] } | undefined)?.ids?.length ?? 0 }))
    expect(await removeOutputs(ids(2500), true)).toBe(true)
    expect(calls.filter((call) => call.path === "/gallery/delete").map((call) => (call.body as { ids: string[] }).ids.length)).toEqual([2000, 500])
    expect(cached(query).pages.flatMap((page) => page.items.map((entry) => entry.id))).toEqual(["keep"])
    expect(cached(query).pages[0]!.total).toBe(1)
    expect(queryClient.getQueryState(boardKeys.all)?.isInvalidated).toBe(true)
  })

  it("packs at most 2000 images into a zip", async () => {
    const calls = mockFetch(() => ({ id: "zip", name: "gallery.zip", count: 2000 }))
    await downloadZip(ids(2500))
    const zips = calls.filter((call) => call.path === "/gallery/zip")
    expect(zips).toHaveLength(1)
    expect((zips[0]!.body as { ids: string[] }).ids).toHaveLength(MAX_BATCH)
  })
})

describe("gallery cache sync", () => {
  it("merges new outputs into a newest-first list with one request", async () => {
    const query: GalleryQuery = { sort: "newest" }
    const observer = new InfiniteQueryObserver(queryClient, galleryListQuery(query))
    const unsubscribe = observer.subscribe(() => {})
    seed(query, [[item("old1"), item("old2")], [item("old3")]], 3)
    const calls = mockFetch((call) => (call.path === "/gallery" ? { items: [item("new1"), item("new2"), item("old1")], next_cursor: "x", total: 5 } : {}))
    await onNewOutputs()
    const lists = calls.filter((call) => call.path === "/gallery")
    expect(lists).toHaveLength(1)
    expect(lists[0]!.query.get("cursor")).toBeNull()
    const data = cached(query)
    expect(data.pages.map((page) => page.items.map((entry) => entry.id))).toEqual([["new1", "new2", "old1", "old2"], ["old3"]])
    expect(data.pages[0]!.total).toBe(5)
    unsubscribe()
  })

  it("does not roll back the gallery total when an older refresh finishes last", async () => {
    const query: GalleryQuery = { sort: "newest" }
    seed(query, [[item("old")]], 1)
    const observer = new InfiniteQueryObserver(queryClient, galleryListQuery(query))
    const unsubscribe = observer.subscribe(() => {})
    let finishOlder!: (page: Page<GalleryItem>) => void
    const olderPage = new Promise<Page<GalleryItem>>((resolve) => {
      finishOlder = resolve
    })
    vi.spyOn(api.gallery, "list")
      .mockReturnValueOnce(olderPage)
      .mockResolvedValueOnce({ items: [item("latest"), item("new"), item("old")], next_cursor: null, total: 3 })
    try {
      const olderRefresh = onNewOutputs()
      await onNewOutputs()
      finishOlder({ items: [item("new"), item("old")], next_cursor: null, total: 2 })
      await olderRefresh
      expect(cached(query).pages[0]!.items.map(({ id }) => id)).toEqual(["latest", "new", "old"])
      expect(cached(query).pages[0]!.total).toBe(3)
    } finally {
      unsubscribe()
    }
  })

  it("does not merge a pending refresh into a recreated query", async () => {
    const query: GalleryQuery = { sort: "newest" }
    seed(query, [[item("old")]], 1)
    const observer = new InfiniteQueryObserver(queryClient, galleryListQuery(query))
    const unsubscribe = observer.subscribe(() => {})
    let finish!: (page: Page<GalleryItem>) => void
    vi.spyOn(api.gallery, "list").mockReturnValueOnce(new Promise((resolve) => { finish = resolve }))
    const refresh = onNewOutputs()
    unsubscribe()
    queryClient.removeQueries({ queryKey: galleryKeys.list(query), exact: true })
    seed(query, [[item("current")]], 1)
    finish({ items: [item("obsolete"), item("old")], next_cursor: null, total: 2 })
    await refresh
    expect(cached(query).pages[0]!.items).toEqual([item("current")])
  })

  it("drops lists that are not on screen (they start over at their first page)", async () => {
    const query: GalleryQuery = { sort: "newest" }
    seed(query, [[item("a")]], 1)
    const calls = mockFetch()
    await onNewOutputs()
    expect(queryClient.getQueryData(galleryKeys.list(query))).toBeUndefined()
    expect(calls.filter((call) => call.path === "/gallery")).toEqual([])
  })

  it("patches an image changed by another client from the server and invalidates boards", async () => {
    const query: GalleryQuery = { sort: "newest" }
    seed(query, [[item("a"), item("b")]], 2)
    queryClient.setQueryData(boardKeys.all, [{ id: "b1", name: "Heroes", description: "", item_count: 2, cover_file_id: "b", created_at: "", updated_at: "" }])
    const calls = mockFetch((call) =>
      call.path === "/gallery/a" ? item("a", { starred: true }) : call.path === "/gallery/b" ? new Response(JSON.stringify({ detail: "gone" }), { status: 404, headers: { "Content-Type": "application/json" } }) : {},
    )
    await onOutputsChanged(["a", "b", "not-loaded"])
    const fetched = calls.map((call) => call.path)
    expect(fetched).toEqual(expect.arrayContaining(["/gallery/a", "/gallery/b"]))
    expect(fetched).not.toContain("/gallery/not-loaded") // not shown anywhere: nothing to patch
    expect(cached(query).pages[0]!.items).toEqual([item("a", { starred: true })])
    expect(queryClient.getQueryState(boardKeys.all)?.isInvalidated).toBe(true)
  })

  it("a remote answer fetched before a local star must not revert it", async () => {
    const query: GalleryQuery = { sort: "newest" }
    seed(query, [[item("a"), item("b")]], 2)
    let finish!: (value: GalleryItem) => void
    vi.spyOn(api.gallery, "get").mockReturnValueOnce(new Promise((resolve) => { finish = resolve }))
    const changed = onOutputsChanged(["a"])
    // the local star lands while the older remote answer is still in flight
    applyStars(["a"], true)
    finish(item("a", { starred: false })) // the server state from before the star
    await changed
    expect(cached(query).pages[0]!.items.find((entry) => entry.id === "a")?.starred).toBe(true)
  })

  it("coalesces a burst of completion events into one refresh", async () => {
    const query: GalleryQuery = { sort: "newest" }
    const observer = new InfiniteQueryObserver(queryClient, galleryListQuery(query))
    const unsubscribe = observer.subscribe(() => {})
    seed(query, [[item("old")]], 1)
    const calls = mockFetch((call) => (call.path === "/gallery" ? { items: [item("new"), item("old")], next_cursor: null, total: 2 } : {}))
    vi.useFakeTimers()
    try {
      const done = Promise.all([queueNewOutputs(), queueNewOutputs(), queueNewOutputs()])
      await vi.advanceTimersByTimeAsync(80)
      await done
      expect(calls.filter((call) => call.path === "/gallery")).toHaveLength(1)
      expect(cached(query).pages[0]!.items.map(({ id }) => id)).toEqual(["new", "old"])
    } finally {
      unsubscribe()
    }
  })

  it("runs exactly one trailing refresh for events that arrive during the fetch", async () => {
    const query: GalleryQuery = { sort: "newest" }
    const observer = new InfiniteQueryObserver(queryClient, galleryListQuery(query))
    const unsubscribe = observer.subscribe(() => {})
    seed(query, [[item("old")]], 1)
    let finish!: (page: Page<GalleryItem>) => void
    vi.spyOn(api.gallery, "list")
      .mockReturnValueOnce(new Promise((resolve) => { finish = resolve }))
      .mockResolvedValue({ items: [item("n2"), item("n1"), item("old")], next_cursor: null, total: 3 })
    vi.useFakeTimers()
    try {
      const first = queueNewOutputs()
      await vi.advanceTimersByTimeAsync(80) // fetch is in flight
      const trailing = Promise.all([queueNewOutputs(), queueNewOutputs()])
      finish({ items: [item("n1"), item("old")], next_cursor: null, total: 2 })
      await first
      await vi.advanceTimersByTimeAsync(80)
      await trailing
      expect(api.gallery.list).toHaveBeenCalledTimes(2)
      expect(cached(query).pages[0]!.items.map(({ id }) => id)).toEqual(["n2", "n1", "old"])
    } finally {
      unsubscribe()
    }
  })

  it("spills the grown head into a second page carrying the old cursor once it passes two pages", async () => {
    const query: GalleryQuery = { sort: "newest" }
    const observer = new InfiniteQueryObserver(queryClient, galleryListQuery(query))
    const unsubscribe = observer.subscribe(() => {})
    const head = Array.from({ length: 130 }, (_, index) => item(`h${index}`))
    seed(query, [head, [item("tail")]], 260)
    const fresh = Array.from({ length: 150 }, (_, index) => item(`n${index}`))
    mockFetch((call) => (call.path === "/gallery" ? { items: [...fresh, item("h0")], next_cursor: "srv-next", total: 410 } : {}))
    await onNewOutputs()
    const data = cached(query)
    // the server page replaces the head and brings its real cursor
    expect(data.pages[0]!.items.map(({ id }) => id)).toEqual([...fresh.map((entry) => entry.id), "h0"])
    expect(data.pages[0]!.next_cursor).toBe("srv-next")
    expect(data.pages[0]!.total).toBe(410)
    // the head's tail continues as the second page, fetched via the new head's cursor:
    // exactly the head items the server page does not already contain (it has 151, not PAGE_SIZE)
    expect(data.pages[1]!.items.map(({ id }) => id)).toEqual(head.slice(1).map(({ id }) => id))
    expect(data.pages[1]!.next_cursor).toBe("c0")
    expect(data.pages[2]!.items.map(({ id }) => id)).toEqual(["tail"])
    expect(data.pageParams).toEqual([null, "srv-next", "c0"])
    unsubscribe()
  })

  it("restarts at the server page when it does not line up with the head", async () => {
    const query: GalleryQuery = { sort: "newest" }
    const observer = new InfiniteQueryObserver(queryClient, galleryListQuery(query))
    const unsubscribe = observer.subscribe(() => {})
    seed(query, [[item("a"), item("b")], [item("c")]], 3)
    mockFetch((call) => (call.path === "/gallery" ? { items: [item("x"), item("y")], next_cursor: "nc", total: 9 } : {}))
    await onNewOutputs()
    expect(cached(query).pages.map((page) => page.items.map(({ id }) => id))).toEqual([["x", "y"]])
    expect(cached(query).pageParams).toEqual([null])
    unsubscribe()
  })

  it("resets to the empty server page and does not merge duplicates", async () => {
    const query: GalleryQuery = { sort: "newest" }
    const observer = new InfiniteQueryObserver(queryClient, galleryListQuery(query))
    const unsubscribe = observer.subscribe(() => {})
    seed(query, [[item("a"), item("b")]], 2)
    const list = vi.spyOn(api.gallery, "list").mockResolvedValueOnce({ items: [item("a"), item("b")], next_cursor: null, total: 2 })
    await onNewOutputs()
    expect(cached(query).pages[0]!.items.map(({ id }) => id)).toEqual(["a", "b"]) // overlap 0: nothing prepended
    list.mockResolvedValueOnce({ items: [], next_cursor: null, total: 0 })
    await onNewOutputs()
    expect(cached(query).pages[0]!.items).toEqual([])
    unsubscribe()
  })

  it("still merges into a starred-only list", async () => {
    const query: GalleryQuery = { sort: "newest", starred: true }
    const observer = new InfiniteQueryObserver(queryClient, galleryListQuery(query))
    const unsubscribe = observer.subscribe(() => {})
    seed(query, [[item("a", { starred: true })]], 1)
    mockFetch((call) => (call.path === "/gallery" ? { items: [item("n", { starred: true }), item("a", { starred: true })], next_cursor: null, total: 2 } : {}))
    await onNewOutputs()
    expect(cached(query).pages[0]!.items.map(({ id }) => id)).toEqual(["n", "a"])
    unsubscribe()
  })

  it("snapshot reset truncates the active list to its first page and drops inactive ones", () => {
    const active: GalleryQuery = { sort: "newest" }
    const observer = new InfiniteQueryObserver(queryClient, galleryListQuery(active))
    const unsubscribe = observer.subscribe(() => {})
    seed(active, [[item("a"), item("b")], [item("c")]], 3)
    const stale: GalleryQuery = { sort: "newest", starred: true }
    seed(stale, [[item("s")]], 1)
    resetGalleryForSnapshot()
    expect(cached(active).pages.map((page) => page.items.map(({ id }) => id))).toEqual([["a", "b"]])
    expect(cached(active).pageParams).toEqual([null])
    expect(queryClient.getQueryData(galleryKeys.list(stale))).toBeUndefined()
    unsubscribe()
  })
})
