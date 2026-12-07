/** Gallery queries, boards & lineage APIs, multi-selection logic, and output actions. */
import { infiniteQueryOptions, queryOptions } from "@tanstack/react-query"
import { toast } from "sonner"
import { api } from "@/api/endpoints"
import { ApiError } from "@/api/http"
import type { Board, GalleryItem, GalleryQuery, LineageNode, LineageResponse } from "@/api/types"
import { navigate } from "@/app/router"
import { errorText } from "@/features/errors/error-text"
import { downloadFile } from "@/features/gallery/files"
import type { ResultItem } from "@/features/gallery/session-store"
import { t } from "@/i18n"
import { applyRemoved, applyStars, batches, boardKeys, galleryKeys, MAX_BATCH, PAGE_SIZE, refreshBoards, refreshFacets, refreshGallery } from "./cache"

export type { Board, LineageNode, LineageResponse }
export { boardKeys, galleryKeys, refreshBoards }

const absent = (error: unknown) => error instanceof ApiError && error.status === 404

export const galleryListQuery = (query: GalleryQuery) =>
  infiniteQueryOptions({
    queryKey: galleryKeys.list(query),
    queryFn: ({ pageParam, signal }) => api.gallery.list({ ...query, limit: PAGE_SIZE, ...(pageParam ? { cursor: pageParam } : {}) }, signal),
    initialPageParam: null as string | null,
    getNextPageParam: (page) => page.next_cursor ?? undefined,
    staleTime: 15_000,
  })

export const galleryFacetsQuery = queryOptions({ queryKey: galleryKeys.facets, queryFn: ({ signal }) => api.gallery.facets(signal), staleTime: 30_000 })

export async function listBoards(signal?: AbortSignal): Promise<Board[]> {
  try {
    const data = await api.boards.list(signal)
    return Array.isArray(data?.items) ? data.items : []
  } catch (error) {
    if (absent(error)) return []
    throw error
  }
}

export async function fetchLineage(fileId: string, signal?: AbortSignal): Promise<LineageResponse | null> {
  try {
    const data = await api.gallery.lineage(fileId, signal)
    if (!data || typeof data !== "object" || !Array.isArray(data.ancestors) || !Array.isArray(data.descendants)) return null
    return { file_id: data.file_id ?? fileId, item: data.item ?? null, ancestors: data.ancestors, siblings: data.siblings ?? [], descendants: data.descendants }
  } catch (error) {
    if (absent(error)) return null
    throw error
  }
}

export const boardsQuery = queryOptions({ queryKey: boardKeys.all, queryFn: ({ signal }) => listBoards(signal), staleTime: 30_000 })
export const lineageQuery = (fileId: string) => queryOptions({ queryKey: boardKeys.lineage(fileId), queryFn: ({ signal }) => fetchLineage(fileId, signal), staleTime: 30_000 })

export const asResult = (item: GalleryItem): ResultItem => ({
  key: item.id,
  fileId: item.id,
  jobId: item.job_id ?? "",
  tab: item.tab === "img2img" || item.tab === "extras" ? item.tab : "txt2img",
  index: 0,
  infotext: item.infotext ?? null,
  width: item.width ?? undefined,
  height: item.height ?? undefined,
  createdAt: Date.parse(item.created_at) || 0,
})

export async function starOutputs(ids: readonly string[], starred: boolean) {
  applyStars(ids, starred)
  try {
    for (const batch of batches(ids)) await api.gallery.star(batch, starred)
    refreshFacets()
  } catch (error) {
    toast.error(t("Could not update the stars"), { description: errorText(error) })
    refreshGallery()
  }
}

export async function removeOutputs(ids: readonly string[], deleteFiles: boolean): Promise<boolean> {
  const id = toast.loading(deleteFiles ? t("Deleting…") : t("Removing…"))
  let count = 0
  const done: string[] = []
  try {
    for (const batch of batches(ids)) {
      count += (await api.gallery.remove(batch, deleteFiles)).count
      done.push(...batch)
    }
    toast.success(deleteFiles ? t("Deleted: {{count}}", { count }) : t("Removed from the gallery: {{count}}", { count }), { id })
    return true
  } catch (error) {
    toast.error(t("Could not remove the images"), { id, description: errorText(error) })
    return false
  } finally {
    applyRemoved(done)
    refreshFacets()
    refreshBoards()
  }
}

export async function downloadZip(ids: readonly string[]) {
  const packed = ids.slice(0, MAX_BATCH)
  if (ids.length > MAX_BATCH) toast.warning(t("A zip holds at most {{count}} images: the first {{count}} selected are packed.", { count: MAX_BATCH }))
  const id = toast.loading(t("Packing {{count}} images…", { count: packed.length }))
  try {
    const result = await api.gallery.zip(packed)
    downloadFile(result.id)
    toast.success(t("Downloading {{name}}", { name: result.name }), { id })
  } catch (error) {
    toast.error(t("Could not pack the images"), { id, description: errorText(error, { 404: t("None of these images are on disk any more.") }) })
  }
}

export async function revealOutput(fileId: string) {
  try {
    await api.gallery.reveal(fileId)
  } catch (error) {
    const forbidden = error instanceof ApiError && error.status === 403
    toast.error(forbidden ? t("Folders can only be opened on the WebUI machine") : t("Could not open the folder"), forbidden ? undefined : { description: errorText(error, { 404: t("The file is no longer on disk.") }) })
  }
}

export const openInPngInfo = (fileId: string) => navigate({ name: "png-info", query: new URLSearchParams({ file: fileId }) })

export type Selection = { ids: ReadonlySet<string>; anchor: string | null }
export type SelectMode = "toggle" | "range" | "only"
export const EMPTY_SELECTION: Selection = { ids: new Set(), anchor: null }

export function select(selection: Selection, order: readonly string[], id: string, mode: SelectMode): Selection {
  if (mode === "only") return { ids: new Set([id]), anchor: id }
  if (mode === "range" && selection.anchor !== null) {
    const from = order.indexOf(selection.anchor)
    const to = order.indexOf(id)
    if (from !== -1 && to !== -1) {
      const [low, high] = from < to ? [from, to] : [to, from]
      const ids = new Set(selection.ids)
      for (const item of order.slice(low, high + 1)) ids.add(item)
      return { ids, anchor: selection.anchor }
    }
  }
  const ids = new Set(selection.ids)
  if (ids.has(id)) ids.delete(id)
  else ids.add(id)
  return { ids, anchor: id }
}

export const modeOf = (e: { shiftKey: boolean; ctrlKey: boolean; metaKey: boolean }): SelectMode => (e.shiftKey ? "range" : "toggle")
export const selectAll = (order: readonly string[]): Selection => ({ ids: new Set(order), anchor: order[0] ?? null })

export function prune(selection: Selection, order: readonly string[]): Selection {
  const listed = new Set(order)
  const ids = new Set([...selection.ids].filter((id) => listed.has(id)))
  if (ids.size === selection.ids.size) return selection
  return { ids, anchor: selection.anchor && ids.has(selection.anchor) ? selection.anchor : null }
}

export const ordered = (selection: Selection, order: readonly string[]): string[] => order.filter((id) => selection.ids.has(id))
