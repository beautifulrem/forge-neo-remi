/** Session generation results stored in sessionStorage, fed by `useProgress` and `restoreRuns`. */
import { create } from "zustand"
import { persist } from "zustand/middleware"
import { useProgress } from "@/api/progress"
import type { FormTab, JobOutput } from "@/api/types"
import { bestEffortStorage, isRecord, isText, mergeTyped } from "@/lib/persist"

export type ResultItem = {
  key: string
  fileId: string
  jobId: string
  tab: FormTab
  index: number
  infotext: string | null
  width?: number
  height?: number
  role?: "grid" | "extra"
  videoId?: string
  createdAt: number
}

export type UpscalePlacement = { source: string; insert: boolean; selectNew: boolean }

export const SESSION_LIMIT = 400

type SessionState = {
  items: ResultItem[]
  selected: string | null
  follow: boolean
  addJob: (job: { jobId: string; tab: FormTab; outputs: readonly JobOutput[]; infotext?: string | null }, placement?: UpscalePlacement) => void
  select: (key: string | null) => void
  setFollow: (follow: boolean) => void
  remove: (key: string) => void
  clear: () => void
}

export const resultKey = (jobId: string, index: number) => `${jobId}:${index}`

/** Maps a job's image outputs into lightbox-ready `ResultItem` entries. */
export function jobOutputsAsItems(
  jobId: string,
  tab: FormTab,
  outputs: readonly JobOutput[],
  fallbackInfotext: string | null | undefined,
  createdAt: number,
): ResultItem[] {
  return outputs
    .filter((o) => (o.kind ?? "image") === "image")
    .map((o, index) => ({
      key: resultKey(jobId, index),
      fileId: o.id,
      jobId,
      tab,
      index,
      infotext: o.infotext ?? fallbackInfotext ?? null,
      width: o.width ?? undefined,
      height: o.height ?? undefined,
      createdAt,
    }))
}

export const useSession = create<SessionState>()(
  persist(
    (set) => ({
      items: [],
      selected: null,
      follow: true,
      addJob: ({ jobId, tab, outputs, infotext }, placement) =>
        set((s) => {
          if (s.items.some((i) => i.jobId === jobId)) return s
          const now = Date.now()
          const video = outputs.find((o) => o.kind === "video")
          const added = outputs
            .filter((o) => (o.kind ?? "image") === "image")
            .map<ResultItem>((o, index) => ({
              key: resultKey(jobId, index),
              fileId: o.id,
              jobId,
              tab,
              index,
              infotext: o.infotext ?? infotext ?? null,
              width: o.width ?? undefined,
              height: o.height ?? undefined,
              ...(o.role ? { role: o.role } : {}),
              ...(video && index === 0 ? { videoId: video.id } : {}),
              createdAt: now,
            }))
          if (added.length === 0) return s
          const at = placement ? s.items.findIndex((i) => i.key === placement.source) : -1
          if (placement && at !== -1) {
            const items = placement.insert ? [...s.items.slice(0, at + 1), ...added, ...s.items.slice(at + 1)] : [...s.items.slice(0, at), ...added, ...s.items.slice(at + 1)]
            return { items: items.slice(0, SESSION_LIMIT), selected: placement.insert && !placement.selectNew ? placement.source : added[0]!.key, follow: true }
          }
          return { items: [...added, ...s.items].slice(0, SESSION_LIMIT), selected: added[0]!.key, follow: true }
        }),
      select: (selected) => set({ selected }),
      setFollow: (follow) => set({ follow }),
      remove: (key) =>
        set((s) => {
          const i = s.items.findIndex((item) => item.key === key)
          if (i === -1) return s
          const items = s.items.filter((item) => item.key !== key)
          return { items, selected: s.selected === key ? (items[Math.min(i, items.length - 1)]?.key ?? null) : s.selected }
        }),
      clear: () => set({ items: [], selected: null, follow: true }),
    }),
    {
      name: "remi-session-results",
      version: 1,
      storage: bestEffortStorage(() => sessionStorage),
      partialize: (s) => ({ items: s.items, selected: s.selected }),
      merge: (persisted, current) => {
        const merged = mergeTyped(persisted, current)
        return { ...merged, items: merged.items.filter(isResultItem) }
      },
    },
  ),
)

function isResultItem(v: unknown): v is ResultItem {
  return isRecord(v) && typeof v.key === "string" && typeof v.fileId === "string" && typeof v.jobId === "string" && typeof v.tab === "string" && typeof v.index === "number" && isText(v.infotext)
}

export const selectedItem = (s: Pick<SessionState, "items" | "selected">): ResultItem | null =>
  (s.selected ? s.items.find((i) => i.key === s.selected) : undefined) ?? s.items[0] ?? null

const upscales = new Map<string, UpscalePlacement>()
export function noteUpscale(jobId: string, placement: UpscalePlacement) {
  upscales.set(jobId, placement)
  while (upscales.size > 50) upscales.delete(upscales.keys().next().value!)
}

let wired = false
export function wireSessionResults(tabs: readonly FormTab[] = ["txt2img", "img2img"]) {
  if (wired) return
  wired = true
  useProgress.subscribe((s, prev) => {
    if (s.last === prev.last) return
    for (const tab of tabs) {
      const job = s.last[tab]
      if (!job || job === prev.last[tab]) continue
      const placement = upscales.get(job.jobId)
      upscales.delete(job.jobId)
      if (!job.error) useSession.getState().addJob({ ...job, tab }, placement)
    }
  })
}
