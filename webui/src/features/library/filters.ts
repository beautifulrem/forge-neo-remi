/** Persisted gallery view state (filters, sort, layout, tile size) and query builder. */
import { create } from "zustand"
import { persist } from "zustand/middleware"
import type { GalleryCategory, GalleryQuery, GallerySort } from "@/api/types"
import { bestEffortStorage, type FieldRules, mergeTyped } from "@/lib/persist"
import { CATEGORY_LABELS, SORT_LABELS } from "./labels"
import { TILE_SIZES, type TileSize } from "./layout"

export const GALLERY_LAYOUTS = ["justified", "masonry"] as const
export type GalleryLayout = (typeof GALLERY_LAYOUTS)[number]

export type GalleryFilters = {
  q: string
  category: GalleryCategory | null
  folder?: string | null
  model: string | null
  boardId?: string | null
  from: string | null
  to: string | null
  starred: boolean
  sort: GallerySort
}

export type GalleryView = Omit<GalleryFilters, "boardId" | "folder"> & {
  boardId: string | null
  folder: string | null
  layout: GalleryLayout
  size: TileSize
  set: (patch: Partial<Omit<GalleryView, "set" | "reset">>) => void
  reset: () => void
}

export const NO_FILTERS: Omit<GalleryFilters, "sort"> & { boardId: string | null; folder: string | null } = {
  q: "",
  category: null,
  folder: null,
  model: null,
  boardId: null,
  from: null,
  to: null,
  starred: false,
}

const VIEW_RULES: FieldRules<GalleryView> = {
  category: [...(Object.keys(CATEGORY_LABELS) as GalleryCategory[]), null],
  sort: Object.keys(SORT_LABELS) as GallerySort[],
  layout: GALLERY_LAYOUTS,
  size: Object.keys(TILE_SIZES) as TileSize[],
}

export const useGalleryView = create<GalleryView>()(
  persist(
    (set) => ({ ...NO_FILTERS, sort: "newest", layout: "justified", size: "m", set: (patch) => set(patch), reset: () => set(NO_FILTERS) }),
    {
      name: "remi-gallery-view",
      version: 1,
      storage: bestEffortStorage(() => localStorage),
      partialize: ({ category, folder, model, boardId, from, to, starred, sort, layout, size }) => ({ category, folder, model, boardId, from, to, starred, sort, layout, size }),
      merge: (persisted, current) => mergeTyped(persisted, current, VIEW_RULES),
    },
  ),
)

const DATE = /^(\d{4})-(\d{2})-(\d{2})$/

export function localDayStart(date: string | null, days = 0): string | null {
  const m = date ? DATE.exec(date) : null
  if (!m) return null
  const day = new Date(Number(m[1]), Number(m[2]) - 1, Number(m[3]) + days)
  return Number.isNaN(day.getTime()) ? null : day.toISOString()
}

export function galleryQuery(f: GalleryFilters): GalleryQuery {
  const q = f.q.trim()
  const since = localDayStart(f.from)
  const until = localDayStart(f.to, 1)
  return {
    sort: f.sort,
    ...(q ? { q } : {}),
    ...(f.category ? { category: f.category } : {}),
    ...(f.folder ? { folder: f.folder } : {}),
    ...(f.model ? { model: f.model } : {}),
    ...(f.boardId ? { board_id: f.boardId } : {}),
    ...(since ? { since } : {}),
    ...(until ? { until } : {}),
    ...(f.starred ? { starred: true } : {}),
  }
}

export const activeFilters = (f: GalleryFilters): number =>
  [f.q.trim(), f.category, f.folder, f.model, f.boardId, f.from || f.to, f.starred].filter(Boolean).length
