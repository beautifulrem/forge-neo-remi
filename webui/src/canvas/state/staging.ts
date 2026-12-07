/** In-place canvas staging store: 1–4 img2img/inpaint candidates overlaid on the active document. */
import { create } from "zustand"
import { useProgress } from "@/api/progress"

export const MAX_STAGED_CANDIDATES = 4

export type StagedCandidate = { fileId: string; width?: number; height?: number; infotext?: string | null; label?: string }
export type StagingSession = {
  candidates: StagedCandidate[]
  index: number
  opacity: number
  compareOriginal: boolean
  splitCompare: boolean
  splitPosition: number
}

type StagingState = {
  sessions: Record<string, StagingSession>
  stayOnCanvas: boolean
  stageCandidates: (docKey: string, candidates: readonly StagedCandidate[]) => void
  next: (docKey: string) => void
  prev: (docKey: string) => void
  select: (docKey: string, index: number) => void
  setOpacity: (docKey: string, opacity: number) => void
  setCompareOriginal: (docKey: string, value: boolean) => void
  toggleSplitCompare: (docKey: string) => void
  setSplitPosition: (docKey: string, position: number) => void
  discardCurrent: (docKey: string) => void
  discardAll: (docKey: string) => void
  setStayOnCanvas: (enabled: boolean) => void
}

const clamp01 = (v: number) => Math.min(1, Math.max(0, v))

export const useCanvasStaging = create<StagingState>()((set) => {
  const edit = (docKey: string, fn: (session: StagingSession) => StagingSession | null) =>
    set((s) => {
      const cur = s.sessions[docKey]
      if (!cur) return s
      const next = fn(cur)
      if (next === cur) return s
      if (!next) {
        const rest = { ...s.sessions }
        delete rest[docKey]
        return { sessions: rest }
      }
      return { sessions: { ...s.sessions, [docKey]: next } }
    })

  return {
    sessions: {},
    stayOnCanvas: false,
    stageCandidates: (docKey, raw) => {
      const candidates = raw.filter((c) => Boolean(c.fileId)).slice(0, MAX_STAGED_CANDIDATES)
      if (candidates.length === 0) return
      set((s) => ({
        sessions: { ...s.sessions, [docKey]: { candidates, index: 0, opacity: 1, compareOriginal: false, splitCompare: false, splitPosition: 0.5 } },
      }))
    },
    next: (docKey) => edit(docKey, (s) => (s.candidates.length <= 1 ? s : { ...s, index: (s.index + 1) % s.candidates.length, compareOriginal: false })),
    prev: (docKey) => edit(docKey, (s) => (s.candidates.length <= 1 ? s : { ...s, index: (s.index - 1 + s.candidates.length) % s.candidates.length, compareOriginal: false })),
    select: (docKey, i) => edit(docKey, (s) => ({ ...s, index: Math.min(s.candidates.length - 1, Math.max(0, i)), compareOriginal: false })),
    setOpacity: (docKey, opacity) => edit(docKey, (s) => ({ ...s, opacity: clamp01(opacity) })),
    setCompareOriginal: (docKey, compareOriginal) => edit(docKey, (s) => ({ ...s, compareOriginal })),
    toggleSplitCompare: (docKey) => edit(docKey, (s) => ({ ...s, splitCompare: !s.splitCompare, compareOriginal: false })),
    setSplitPosition: (docKey, pos) => edit(docKey, (s) => ({ ...s, splitPosition: clamp01(pos) })),
    discardCurrent: (docKey) =>
      edit(docKey, (s) => {
        const candidates = s.candidates.filter((_, i) => i !== s.index)
        return candidates.length === 0 ? null : { ...s, candidates, index: Math.min(s.index, candidates.length - 1) }
      }),
    discardAll: (docKey) => edit(docKey, () => null),
    setStayOnCanvas: (stayOnCanvas) => set({ stayOnCanvas }),
  }
})

const focusRequests = new Map<string, number>()
export const requestStagingFocus = (docKey: string) => void focusRequests.set(docKey, Date.now())
export function takeStagingFocus(docKey: string): boolean {
  const asked = focusRequests.get(docKey)
  focusRequests.delete(docKey)
  return asked !== undefined && Date.now() - asked < 5_000
}

let wired = false
export function wireImg2imgStaging() {
  if (wired) return
  wired = true
  useProgress.subscribe((s, prev) => {
    const job = s.last.img2img
    if (!job || job === prev.last.img2img || job.error || !useCanvasStaging.getState().stayOnCanvas) return
    const candidates: StagedCandidate[] = job.outputs
      .filter((o) => (o.kind ?? "image") === "image" && !o.role)
      .slice(0, MAX_STAGED_CANDIDATES)
      .map((o) => ({ fileId: o.id, width: o.width ?? undefined, height: o.height ?? undefined, infotext: o.infotext ?? job.infotext ?? null }))
    if (candidates.length > 0) useCanvasStaging.getState().stageCandidates("img2img", candidates)
  })
}
