/** Display labels of the gallery (English keys, translated at render). */
import type { GalleryCategory, GallerySort } from "@/api/types"

export const CATEGORY_LABELS: Record<GalleryCategory, string> = {
  txt2img: "txt2img",
  img2img: "img2img",
  extras: "Extras",
  grids: "Grids",
  saved: "Saved",
  other: "Other",
}

export const SORT_LABELS: Record<GallerySort, string> = {
  newest: "Newest first",
  oldest: "Oldest first",
  name: "File name",
  largest: "Largest first",
}

export { formatBytes } from "@/lib/format"

/** Local date `YYYY-MM-DD`, `days` before today. */
export function daysAgo(days: number, now = new Date()): string {
  const date = new Date(now.getFullYear(), now.getMonth(), now.getDate() - days)
  return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}-${String(date.getDate()).padStart(2, "0")}`
}
