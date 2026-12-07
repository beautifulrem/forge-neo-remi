/** Image size helpers and hooks: aspect presets at a pixel budget, "W x H" text, and form writes. */
import type { ClipboardEvent } from "react"
import { runChangeEffects } from "@/ui/actions"
import { useForm } from "@/ui/hooks"
import type { SliderNode } from "@/ui/schema"

export type Dimensions = { width: number; height: number }

export const ASPECTS: readonly (readonly [number, number])[] = [
  [1, 1],
  [4, 3],
  [3, 4],
  [3, 2],
  [2, 3],
  [16, 9],
  [9, 16],
  [21, 9],
  [9, 21],
]

type Bounds = { step?: number; minimum?: number; maximum?: number }

/**
 * The size with aspect `w:h` whose area is closest to `area`, on a `step`
 * grid (default 64) and within bounds.
 */
export function aspectSize([w, h]: readonly [number, number], area: number, { step = 64, minimum = 64, maximum = 4096 }: Bounds = {}): Dimensions {
  const snap = (value: number) => Math.min(maximum, Math.max(minimum, Math.round(value / step) * step))
  const width = Math.sqrt((area * w) / h)
  return { width: snap(width), height: snap(area / width) }
}

/** The ratio closest to `size` among `ASPECTS`, if within 3 %. */
export function matchAspect({ width, height }: Dimensions): readonly [number, number] | null {
  if (width <= 0 || height <= 0) return null
  const ratio = width / height
  let best: readonly [number, number] | null = null
  let error = Infinity
  for (const aspect of ASPECTS) {
    const e = Math.abs(Math.log(ratio / (aspect[0] / aspect[1])))
    if (e < error) {
      best = aspect
      error = e
    }
  }
  return error < 0.03 ? best : null
}

/** "1024x768", "1024 × 768", "1024*768", "1024, 768" → dimensions. */
export function parseSize(text: string): Dimensions | null {
  const match = /^\s*(\d{2,5})\s*(?:[x×X*,]|\s)\s*(\d{2,5})\s*$/.exec(text)
  if (!match) return null
  const width = Number(match[1])
  const height = Number(match[2])
  return width > 0 && height > 0 ? { width, height } : null
}

/** Sets core width/height as a user edit (clamped to the sliders; runs their on_change). */
export function useSetSize() {
  const { store, formId } = useForm()
  return (size: Dimensions) => {
    const state = store.getState()
    const nodes = state.index.inputs.get("core")
    if (!nodes?.has("width") || !nodes.has("height")) return
    const clampTo = (name: "width" | "height", value: number) => {
      const node = nodes.get(name) as SliderNode | undefined
      const override = state.overrides.core?.[name]
      const min = override?.minimum ?? node?.minimum ?? 64
      const max = override?.maximum ?? node?.maximum ?? 4096
      return Math.min(max, Math.max(min, Math.round(value)))
    }
    state.setValues("core", { width: clampTo("width", size.width), height: clampTo("height", size.height) })
    runChangeEffects({ store, tab: formId }, "core", ["width", "height"])
  }
}

/** Handles pasted "W x H" text into non-prompt fields. */
export function usePasteSize() {
  const setSize = useSetSize()
  return (event: ClipboardEvent) => {
    if ((event.target as HTMLElement).closest("[data-slot=prompt-editor], textarea")) return
    const size = parseSize(event.clipboardData.getData("text"))
    if (!size) return
    event.preventDefault()
    setSize(size)
  }
}
