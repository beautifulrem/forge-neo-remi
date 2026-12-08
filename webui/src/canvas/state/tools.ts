/** Shared persisted canvas tool settings (`remi-canvas-tools`). */
import { create } from "zustand"
import { persist } from "zustand/middleware"
import { bestEffortStorage, isRecord, mergeTyped } from "@/lib/persist"

export const TOOLS = ["brush", "eraser", "fill", "rect", "lasso", "eyedropper", "hand"] as const
export type Tool = (typeof TOOLS)[number]
export type BrushSettings = { size: number; opacity: number; softness: number }

export type ToolState = {
  tool: Tool
  brush: BrushSettings
  eraser: BrushSettings
  color: string
  recent: string[]
  fillTolerance: number
  fillSample: "layer" | "image"
  maskColor: string
  maskOpacity: number
  sketchOpacity: number
  layerVisible: boolean
  imageVisible: boolean
  pressure: boolean
  wheel: "zoom" | "pan"
  previewBlur: boolean
  previewArea: boolean
}

export type ToolActions = {
  setTool: (tool: Tool) => void
  setBrush: (patch: Partial<BrushSettings>) => void
  setEraser: (patch: Partial<BrushSettings>) => void
  setColor: (color: string) => void
  rememberColor: (color: string) => void
  set: (patch: Partial<Omit<ToolState, "brush" | "eraser">>) => void
}

export const MIN_SIZE = 1
export const MAX_SIZE = 1024
export const MASK_COLORS = ["#ff3b6b", "#ffffff", "#000000", "#2f80ff", "#22c55e", "#facc15"] as const
export const MASK_COLOR_NAMES: Record<(typeof MASK_COLORS)[number], string> = {
  "#ff3b6b": "Pink", "#ffffff": "White", "#000000": "Black", "#2f80ff": "Blue", "#22c55e": "Green", "#facc15": "Yellow",
}
export const SWATCHES = ["#000000", "#ffffff", "#7f7f7f", "#ff3b30", "#ff9500", "#ffcc00", "#34c759", "#00c7be", "#007aff", "#5856d6", "#af52de", "#ff2d55"] as const

const clamp = (v: number, min: number, max: number) => Math.min(max, Math.max(min, v))
export const sizeToSlider = (size: number) => (Math.log(clamp(size, MIN_SIZE, MAX_SIZE)) / Math.log(MAX_SIZE)) * 100
export const sliderToSize = (value: number) => Math.round(clamp(MAX_SIZE ** (value / 100), MIN_SIZE, MAX_SIZE))
export const stepSize = (size: number, dir: 1 | -1) => Math.round(clamp(dir > 0 ? Math.max(size + 1, size * 1.12) : Math.min(size - 1, size / 1.12), MIN_SIZE, MAX_SIZE))

const DEFAULTS: ToolState = {
  tool: "brush",
  brush: { size: 48, opacity: 1, softness: 0 },
  eraser: { size: 48, opacity: 1, softness: 0 },
  color: "#ff3b30",
  recent: [],
  fillTolerance: 32,
  fillSample: "layer",
  maskColor: MASK_COLORS[0],
  maskOpacity: 0.55,
  sketchOpacity: 1,
  layerVisible: true,
  imageVisible: true,
  pressure: true,
  wheel: "zoom",
  previewBlur: false,
  previewArea: false,
}

const fixBrush = (b: BrushSettings): BrushSettings => ({ size: clamp(Math.round(b.size), MIN_SIZE, MAX_SIZE), opacity: clamp(b.opacity, 0.01, 1), softness: clamp(b.softness, 0, 1) })
const isHex = (v: unknown): v is string => typeof v === "string" && /^#[0-9a-f]{6}$/i.test(v)
const finite = (v: unknown, fb: number) => (typeof v === "number" && Number.isFinite(v) ? v : fb)
const storedBrush = (v: unknown, fb: BrushSettings): BrushSettings => {
  const b = isRecord(v) ? v : {}
  return fixBrush({ size: finite(b.size, fb.size), opacity: finite(b.opacity, fb.opacity), softness: finite(b.softness, fb.softness) })
}
const RULES = { tool: TOOLS, fillSample: ["layer", "image"], wheel: ["zoom", "pan"], maskColor: MASK_COLORS, color: isHex } as const

export const useTools = create<ToolState & ToolActions>()(
  persist(
    (set) => ({
      ...DEFAULTS,
      setTool: (tool) => set({ tool }),
      setBrush: (patch) => set((s) => ({ brush: fixBrush({ ...s.brush, ...patch }) })),
      setEraser: (patch) => set((s) => ({ eraser: fixBrush({ ...s.eraser, ...patch }) })),
      setColor: (color) => set({ color: color.toLowerCase() }),
      rememberColor: (color) => set((s) => ({ recent: [color.toLowerCase(), ...s.recent.filter((c) => c !== color.toLowerCase())].slice(0, 8) })),
      set: (patch) => set(patch),
    }),
    {
      name: "remi-canvas-tools",
      version: 1,
      storage: bestEffortStorage(() => localStorage),
      merge: (persisted, current) => {
        const p = mergeTyped<ToolState & ToolActions>(persisted, current, RULES)
        return {
          ...p,
          brush: storedBrush(p.brush, DEFAULTS.brush),
          eraser: storedBrush(p.eraser, DEFAULTS.eraser),
          recent: p.recent.filter(isHex).slice(0, 8),
          fillTolerance: clamp(p.fillTolerance, 0, 255),
          maskOpacity: clamp(p.maskOpacity, 0.05, 1),
          sketchOpacity: clamp(p.sketchOpacity, 0.05, 1),
        }
      },
    },
  ),
)
