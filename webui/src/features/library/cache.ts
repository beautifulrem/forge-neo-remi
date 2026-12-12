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

// Item-id sets are memoized per page object so change patches skip untouched
// pages instead of rescanning every loaded item.
const pageIdSets = new WeakMap<Page<GalleryItem>, Set<string>>()
const idsOf = (page: Page<GalleryItem>) => {
  let set = pageIdSets.get(page)
  if (!set) pageIdSets.set(page, (set = new Set(page.items.map((entry) => entry.id))))
  return set
}

export function batches<T>(items: readonly T[], size = MAX_BATCH): T[][] {
  const out: T[][] = []
  for (let i = 0; i < items.length; i += size) out.push(items.slice(i, i + size))
  return out
}

function patch(targets: ReadonlySet<string>, edit: (item: GalleryItem, query: GalleryQuery) => GalleryItem | null) {
  const ids = [...targets] // expanded once, not per page
  for (const q of lists()) {
    const filters = queryOf(q)
    queryClient.setQueryData<ListData>(q.queryKey, (data) => {
      if (!data) return data
      let dropped = 0
      const pages = data.pages.map((page) => {
        const known = idsOf(page)
        if (!ids.some((id) => known.has(id))) return page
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
// Remote answers in flight, keyed by item id: each call's unique token — a
// newer call or a local star/delete invalidates an older answer so it can
// never revert newer state. Bounded: entries live only while a call is open.
const pendingEdits = new Map<string, symbol>()
function remember(ids: readonly string[]) {
  const until = Date.now() + ECHO_MS
  for (const id of ids) {
    recent.set(id, until)
    pendingEdits.delete(id) // a local edit invalidates any remote answer in flight for it
  }
  if (recent.size > 20_000) for (const [id, time] of recent) if (time < Date.now()) recent.delete(id)
}
const isEcho = (ids: readonly string[]) => ids.length > 0 && ids.every((id) => (recent.get(id) ?? 0) > Date.now())

export function applyStars(ids: readonly string[], starred: boolean) {
  remember(ids)
  const wanted = new Set(ids)
  patch(wanted, (item, q) => (wanted.has(item.id) ? (q.starred && !starred ? null : { ...item, starred }) : item))
}

export function applyRemoved(ids: readonly string[]) {
  remember(ids)
  const gone = new Set(ids)
  patch(gone, (item) => (gone.has(item.id) ? null : item))
}

// job.completed bursts coalesce: one refresh per ~60ms window, one in flight,
// and arrivals during a fetch schedule exactly one trailing refresh.
const NEW_OUTPUTS_WINDOW_MS = 60
let outputsTimer: ReturnType<typeof setTimeout> | null = null
let outputsRunning = false
let outputsDirty = false
let outputsWaiters: (() => void)[] = []

async function fireNewOutputs() {
  outputsTimer = null
  outputsRunning = true
  outputsDirty = false
  const done = outputsWaiters
  outputsWaiters = []
  try {
    await onNewOutputs()
  } finally {
    outputsRunning = false
    for (const resolve of done) resolve()
    if (outputsDirty) outputsTimer = setTimeout(fireNewOutputs, NEW_OUTPUTS_WINDOW_MS)
  }
}

/** The ws-event entry point: batch job.completed/failed output announcements. */
export function queueNewOutputs(): Promise<void> {
  return new Promise((resolve) => {
    outputsWaiters.push(resolve)
    if (outputsRunning) {
      outputsDirty = true
      return
    }
    outputsTimer ??= setTimeout(fireNewOutputs, NEW_OUTPUTS_WINDOW_MS)
  })
}

/** Reconnect/snapshot: active lists restart at their first page (the fresh
 * snapshot replaces it), inactive ones are dropped instead of refetched. */
export function resetGalleryForSnapshot() {
  for (const q of lists()) {
    if (!q.isActive()) {
      queryClient.removeQueries({ queryKey: q.queryKey, exact: true })
      continue
    }
    const data = q.state.data
    if (data && data.pages.length > 1) {
      queryClient.setQueryData<ListData>(q.queryKey, { pages: data.pages.slice(0, 1), pageParams: data.pageParams.slice(0, 1) })
    }
    void queryClient.invalidateQueries({ queryKey: q.queryKey, exact: true })
  }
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
      let staleHead = false
      queryClient.setQueryData<ListData>(q.queryKey, (cur) => {
        // A late response must not roll back a star/delete or a recreated query.
        if (!cur || cur !== data) {
          // The head changed while this page was in flight: a plain drop could
          // lose an insert that raced it, so one trailing refresh re-reads.
          staleHead = cur !== data
          return cur
        }
        const [head, ...rest] = cur.pages
        if (!head) return { pages: [first], pageParams: [null] }
        const headIds = idsOf(head)
        const overlap = first.items.findIndex((entry) => headIds.has(entry.id))
        // The fetched page claims `overlap` new items in front of the head it shares:
        // its tail must BE the head's start, and a known total must grow by exactly that.
        const aligns = overlap >= 0 && first.items.slice(overlap).every((entry, i) => entry.id === head.items[i]?.id)
        const totalsAgree = typeof first.total !== "number" || typeof head.total !== "number" || first.total === head.total + overlap
        if (overlap < 0 || !aligns || !totalsAgree) return { pages: [first], pageParams: [null] }
        const merged = [...first.items.slice(0, overlap), ...head.items]
        if (merged.length > 2 * PAGE_SIZE) {
          // The head cannot grow forever: the server's page replaces it (its real
          // cursor paginates correctly), and the head's tail spills into a second
          // page that keeps the old continuation cursor.
          return {
            ...cur,
            pages: [first, { ...head, items: merged.slice(first.items.length), total: null }, ...rest],
            pageParams: [null, first.next_cursor ?? null, ...cur.pageParams.slice(1)],
          }
        }
        return { ...cur, pages: [{ ...head, items: merged, total: first.total ?? head.total }, ...rest] }
      })
      if (staleHead) void queueNewOutputs()
    }),
  )
}

export async function onOutputsChanged(ids: readonly string[] | undefined) {
  if (ids && isEcho(ids)) return
  refreshFacets()
  refreshBoards()
  if (!ids || ids.length === 0 || ids.length >= EVENT_IDS) return refreshGallery()
  const pages = lists().flatMap((q) => q.state.data?.pages ?? [])
  const shown = ids.filter((id) => pages.some((p) => idsOf(p).has(id)))
  if (shown.length === 0) return
  if (shown.length > PATCH_LIMIT) return refreshGallery()
  const fresh = new Map<string, GalleryItem | null>()
  const tokens = new Map<string, symbol>()
  for (const id of shown) {
    const token = Symbol(id) // the latest call for this id wins
    tokens.set(id, token)
    pendingEdits.set(id, token)
  }
  await Promise.all(
    shown.map(async (id) => {
      const token = tokens.get(id)!
      try {
        const item = await api.gallery.get(id)
        if (pendingEdits.get(id) === token) fresh.set(id, item)
      } catch (error) {
        if (error instanceof ApiError && error.status === 404 && pendingEdits.get(id) === token) fresh.set(id, null)
      }
    }),
  )
  patch(new Set(shown), (item, q) => {
    // re-check at patch time: a local edit or a newer remote call landing
    // while the fetches ran leaves this answer stale for its id
    if (!fresh.has(item.id) || pendingEdits.get(item.id) !== tokens.get(item.id)) return item
    const next = fresh.get(item.id) ?? null
    // a delayed star must not resurrect a locally deleted / unstarred item
    return next && !(q.starred && !next.starred) ? next : null
  })
  for (const [id, token] of tokens) {
    if (pendingEdits.get(id) === token) pendingEdits.delete(id)
  }
}
