/** Preset sizes as select options: `W x H` values, readable labels and an MP / aspect hint. */
import type { SelectOption } from "@/components/SearchSelect"
import { reducedRatio } from "@/lib/aspect-ratio"

export type Size = [width: number, height: number]

/** `16:9`-style aspect of a size (reduced). */
export function aspect(width: number, height: number): string {
  const [rw, rh] = reducedRatio(width, height)
  return `${rw}:${rh}`
}

export function presetOptions(sizes: readonly Size[]): SelectOption[] {
  return sizes
    .filter(([width, height]) => width > 0 && height > 0)
    .map(([width, height]) => ({
      value: `${width}x${height}`,
      label: `${width} × ${height}`,
      hint: `${((width * height) / 1_000_000).toFixed(2)} MP · ${aspect(width, height)}`,
    }))
}
