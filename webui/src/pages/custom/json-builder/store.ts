/** Persisted JSON Builder draft store (`localStorage` key `remi-json-builder`). */
import { create } from "zustand"
import { persist } from "zustand/middleware"
import { bestEffortStorage } from "@/lib/persist"
import {
  ASPECT_RATIOS,
  type AspectRatio,
  type Box,
  type BuilderDraft,
  CANVAS_TYPES,
  DEFAULT_VGL,
  fromDraft,
  isFiniteBox,
  isObject,
  type Item,
  LABELS,
  type LayoutDraft,
  newItem,
  PROMPT_FORMATS,
  type PromptFormat,
  rescaleBox,
  type VglFields,
} from "./model"

export type BuilderState = Omit<BuilderDraft, "format" | "vgl"> & {
  format: PromptFormat
  vgl: VglFields
  committedWidth: number
  committedHeight: number
  draftRevision: number
  mp: number
  ar: AspectRatio
  lastId: number
  set: (patch: Partial<Pick<BuilderState, "caption" | "meta" | "extra" | "canvas" | "mp" | "ar" | "format">>) => void
  setVgl: (patch: Partial<VglFields>) => void
  setSize: (width: number, height: number, rescale?: boolean) => void
  addItem: () => void
  updateItem: (id: number, patch: Partial<Omit<Item, "id">>) => void
  setBox: (id: number, bbox: Box) => void
  removeItem: (id: number) => void
  clearItems: () => void
  load: (draft: LayoutDraft) => void
}

const INITIAL = { width: 1024, height: 1024, committedWidth: 1024, committedHeight: 1024, draftRevision: 0, caption: "", meta: "", extra: "", canvas: "single", mp: 1, ar: "1:1", format: "moss" } as const

export const useBuilder = create<BuilderState>()(
  persist(
    (set) => ({
      ...INITIAL,
      vgl: { ...DEFAULT_VGL },
      items: [newItem(1, INITIAL.width, INITIAL.height)],
      lastId: 1,
      set: (patch) => set(patch),
      setVgl: (patch) => set((s) => ({ vgl: { ...s.vgl, ...patch } })),
      setSize: (width, height, rescale = false) =>
        set((s) =>
          rescale
            ? { width, height, committedWidth: width, committedHeight: height, items: s.items.map((it) => ({ ...it, bbox: rescaleBox(it.bbox, s.committedWidth, s.committedHeight, width, height) })) }
            : { width, height },
        ),
      addItem: () => set((s) => ({ items: [...s.items, newItem(s.lastId + 1, s.width, s.height, s.items.length)], lastId: s.lastId + 1 })),
      updateItem: (id, patch) => set((s) => ({ items: s.items.map((it) => (it.id === id ? { ...it, ...patch } : it)) })),
      setBox: (id, bbox) => set((s) => ({ items: s.items.map((it) => (it.id === id ? { ...it, bbox } : it)) })),
      removeItem: (id) =>
        set((s) => {
          const items = s.items.filter((it) => it.id !== id)
          return items.length ? { items } : { items: [newItem(s.lastId + 1, s.width, s.height)], lastId: s.lastId + 1 }
        }),
      clearItems: () => set((s) => ({ items: [newItem(s.lastId + 1, s.width, s.height)], lastId: s.lastId + 1 })),
      load: (draft) => set((s) => ({ ...fromDraft(draft, s.lastId), committedWidth: draft.width, committedHeight: draft.height, draftRevision: s.draftRevision + 1 })),
    }),
    {
      name: "remi-json-builder",
      version: 1,
      storage: bestEffortStorage(() => localStorage),
      partialize: ({ committedWidth, committedHeight, caption, meta, extra, canvas, items, mp, ar, lastId, format, vgl }) => ({
        width: committedWidth,
        height: committedHeight,
        caption,
        meta,
        extra,
        canvas,
        items,
        mp,
        ar,
        lastId,
        format,
        vgl,
      }),
      merge: (persisted, current) => ({ ...current, ...restore(persisted) }),
    },
  ),
)

// Function declarations so `persist` rehydration inside `create()` can call them before module init finishes.
function positive(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v) && v > 0
}
function str(v: unknown): v is string {
  return typeof v === "string"
}
function itemId(v: unknown): v is number {
  return Number.isSafeInteger(v) && (v as number) >= 0 && (v as number) <= 1e9
}

function restoreItem(value: unknown): Item | null {
  if (!isObject(value)) return null
  if (!itemId(value.id) || !isFiniteBox(value.bbox) || !(LABELS as readonly unknown[]).includes(value.label) || !str(value.caption) || !str(value.text)) return null
  return { id: value.id, label: value.label as Item["label"], caption: value.caption, text: value.text, bbox: [...value.bbox] as Box }
}

/** The well-formed parts of a stored draft. */
export function restore(persisted: unknown): Partial<BuilderState> {
  if (!isObject(persisted)) return {}
  const out: Partial<BuilderState> = {}
  if (positive(persisted.width) && positive(persisted.height)) {
    out.width = out.committedWidth = persisted.width
    out.height = out.committedHeight = persisted.height
  }
  if (str(persisted.caption)) out.caption = persisted.caption
  if (str(persisted.meta)) out.meta = persisted.meta
  if (str(persisted.extra)) out.extra = persisted.extra
  if ((CANVAS_TYPES as readonly unknown[]).includes(persisted.canvas)) out.canvas = persisted.canvas as BuilderState["canvas"]
  if ((PROMPT_FORMATS as readonly unknown[]).includes(persisted.format)) out.format = persisted.format as PromptFormat
  if (isObject(persisted.vgl)) {
    const restored: VglFields = { ...DEFAULT_VGL }
    for (const key of Object.keys(DEFAULT_VGL) as (keyof VglFields)[]) if (str(persisted.vgl[key])) restored[key] = persisted.vgl[key]
    out.vgl = restored
  }
  if (positive(persisted.mp)) out.mp = persisted.mp
  if ((ASPECT_RATIOS as readonly unknown[]).includes(persisted.ar)) out.ar = persisted.ar as AspectRatio
  const items = Array.isArray(persisted.items) ? persisted.items.map(restoreItem).filter((it): it is Item => it !== null) : []
  if (items.length && new Set(items.map((it) => it.id)).size === items.length) {
    out.items = items
    out.lastId = Math.max(...items.map((it) => it.id), itemId(persisted.lastId) ? persisted.lastId : 0)
  }
  return out
}
