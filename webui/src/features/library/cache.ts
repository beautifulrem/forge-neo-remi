/** Cached gallery page updates (new outputs, star/remove patches, remote sync); kept tiny for ws-bridge. */
import type { InfiniteData, Query } from "@tanstack/react-query"
import { api } from "@/api/endpoints"
import { ApiError } from "@/api/http"
import { queryClient } from "@/api/queries"
import type { GalleryItem, GalleryQuery, Page } from "@/api/types"

export const PAGE_SIZE = 120
export const MAX_BATCH = 2000
const PATCH_LIMIT = 20
const EVENT_IDS = 200
const ECHO_MS = 10_000

export const galleryKeys = {
  all: ["gallery"] as const,
  lists: ["gallery", "list"] as const,
  list: (query: GalleryQuery) => ["gallery", "list", query] as const,
  facets: ["gallery", "facets"] as const,
}

export const boardKeys = {
  all: ["gallery", "boards"] as const,
  lineage: (fileId: string) => ["gallery", "lineage", fileId] as const,
}

export const refreshBoards = () => void queryClient.invalidateQueries({ queryKey: boardKeys.all })
export const refreshFacets = () => void queryClient.invalidateQueries({ queryKey: galleryKeys.facets })
export const refreshGallery = () => void queryClient.invalidateQueries({ queryKey: galleryKeys.all })

type ListData = InfiniteData<Page<GalleryItem>, string | null>
type ListQuery = Query<ListData, Error, ListData, readonly unknown[]>
const appliedRefreshes = new WeakMap<ListQuery, number>()
let nextRefresh = 0

const lists = () => queryClient.getQueryCache().findAll({ queryKey: galleryKeys.lists }) as ListQuery[]
const queryOf = (q: ListQuery) => (q.queryKey[2] ?? {}) as GalleryQuery

export function batches<T>(items: readonly T[], size = MAX_BATCH): T[][] {
  const out: T[][] = []
  for (let i = 0; i < items.length; i += size) out.push(items.slice(i, i + size))
  return out
}

function patch(edit: (item: GalleryItem, query: GalleryQuery) => GalleryItem | null) {
  for (const q of lists()) {
    const filters = queryOf(q)
    queryClient.setQueryData<ListData>(q.queryKey, (data) => {
      if (!data) return data
      let dropped = 0
      const pages = data.pages.map((page) => {
        const items: GalleryItem[] = []
        for (const item of page.items) {
          const next = edit(item, filters)
          if (next) items.push(next)
          else dropped++
        }
        return { ...page, items }
      })
      if (dropped && pages[0] && typeof pages[0].total === "number") pages[0] = { ...pages[0], total: Math.max(0, pages[0].total - dropped) }
      return { ...data, pages }
    })
  }
}

const recent = new Map<string, number>()
function remember(ids: readonly string[]) {
  const until = Date.now() + ECHO_MS
  for (const id of ids) recent.set(id, until)
  if (recent.size > 20_000) for (const [id, time] of recent) if (time < Date.now()) recent.delete(id)
}
const isEcho = (ids: readonly string[]) => ids.length > 0 && ids.every((id) => (recent.get(id) ?? 0) > Date.now())

export function applyStars(ids: readonly string[], starred: boolean) {
  remember(ids)
  const wanted = new Set(ids)
  patch((item, q) => (wanted.has(item.id) ? (q.starred && !starred ? null : { ...item, starred }) : item))
}

export function applyRemoved(ids: readonly string[]) {
  remember(ids)
  const gone = new Set(ids)
  patch((item) => (gone.has(item.id) ? null : item))
}

export async function onNewOutputs() {
  refreshFacets()
  const refresh = ++nextRefresh
  await Promise.all(
    lists().map(async (q) => {
      const data = q.state.data
      if (!q.isActive() || !data) {
        queryClient.removeQueries({ queryKey: q.queryKey, exact: true })
        return
      }
      const filters = queryOf(q)
      if ((filters.sort ?? "newest") !== "newest") {
        await queryClient.invalidateQueries({ queryKey: q.queryKey, exact: true, refetchType: data.pages.length <= 1 ? "active" : "none" })
        return
      }
      let first: Page<GalleryItem>
      try {
        first = await api.gallery.list({ ...filters, limit: PAGE_SIZE })
      } catch {
        return
      }
      if (queryClient.getQueryCache().get(q.queryHash) !== q || (appliedRefreshes.get(q) ?? 0) > refresh) return
      appliedRefreshes.set(q, refresh)
      queryClient.setQueryData<ListData>(q.queryKey, (cur) => {
        if (!cur) return cur
        const known = new Set(cur.pages.flatMap((p) => p.items.map((i) => i.id)))
        const overlap = first.items.findIndex((i) => known.has(i.id))
        if (overlap === -1) return first.items.length ? { pages: [first], pageParams: [null] } : cur
        const [head, ...rest] = cur.pages
        if (!head) return cur
        return { ...cur, pages: [{ ...head, items: [...first.items.slice(0, overlap), ...head.items], total: first.total ?? head.total }, ...rest] }
      })
    }),
  )
}

export async function onOutputsChanged(ids: readonly string[] | undefined) {
  if (ids && isEcho(ids)) return
  refreshFacets()
  refreshBoards()
  if (!ids || ids.length === 0 || ids.length >= EVENT_IDS) return refreshGallery()
  const cached = new Set(lists().flatMap((q) => q.state.data?.pages.flatMap((p) => p.items.map((i) => i.id)) ?? []))
  const shown = ids.filter((id) => cached.has(id))
  if (shown.length === 0) return
  if (shown.length > PATCH_LIMIT) return refreshGallery()
  const fresh = new Map<string, GalleryItem | null>()
  await Promise.all(
    shown.map(async (id) => {
      try {
        fresh.set(id, await api.gallery.get(id))
      } catch (error) {
        if (error instanceof ApiError && error.status === 404) fresh.set(id, null)
      }
    }),
  )
  patch((item, q) => {
    if (!fresh.has(item.id)) return item
    const next = fresh.get(item.id) ?? null
    return next && !(q.starred && !next.starred) ? next : null
  })
}
