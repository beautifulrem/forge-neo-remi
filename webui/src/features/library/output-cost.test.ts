import { InfiniteQueryObserver } from "@tanstack/react-query"
import { expect, it, vi } from "vitest"
import { api } from "@/api/endpoints"
import { queryClient } from "@/api/queries"
import type { GalleryItem, GalleryQuery } from "@/api/types"
import * as gallery from "./cache"
import { galleryListQuery } from "./queries"

it("bounds burst refresh work independently of the number of loaded gallery items", async () => {
  const query: GalleryQuery = { sort: "newest" }
  const key = gallery.galleryKeys.list(query)
  const size = gallery.PAGE_SIZE
  let reads = 0
  const item = (i: number): GalleryItem => ({
    get id() {
      reads++
      return `file-${i}`
    },
    name: `${i}.png`, width: 32, height: 32, size: 10, mime: "image/png", starred: false,
    created_at: new Date(1700000000000 + i * 1000).toISOString(), category: "txt2img", model: null, infotext: null,
  })
  const page = (first: number, total: number) => ({
    items: Array.from({ length: size }, (_, i) => item(first - i)),
    next_cursor: first === size ? null : String(first - size),
    total,
  })
  const count = 100 * size
  const seed = {
    pages: Array.from({ length: 100 }, (_, i) => page(count - i * size, count)),
    pageParams: Array.from({ length: 100 }, (_, i) => i === 0 ? null : String(count - i * size)),
  }
  queryClient.setQueryData(key, seed)
  const observer = new InfiniteQueryObserver(queryClient, galleryListQuery(query))
  const unsubscribe = observer.subscribe(() => {})
  const list = vi.spyOn(api.gallery, "list").mockImplementation(async () => page(count + 20, count + 20))
  try {
    reads = 0
    await Promise.all(Array.from({ length: 20 }, () => gallery.queueNewOutputs()))
    const data = queryClient.getQueryData<typeof seed>(key)!
    const requests = list.mock.calls.length
    const idReads = reads
    const longest = Math.max(...data.pages.map((p) => p.items.length))
    expect(data.pages.flatMap((p) => p.items.map((i) => i.id))).toEqual(Array.from({ length: count + 20 }, (_, i) => `file-${count + 20 - i}`))
    expect(data.pages[0]!.total).toBe(count + 20)
    expect(data.pageParams).toHaveLength(data.pages.length)
    expect(data.pages.at(-1)!.next_cursor).toBeNull()
    expect(requests).toBeLessThanOrEqual(2)
    expect(idReads).toBeLessThan(20 * size)
    expect(longest).toBeLessThanOrEqual(2 * size)
  } finally {
    list.mockRestore()
    unsubscribe()
    queryClient.clear()
  }
})
