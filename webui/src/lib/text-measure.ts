/** Shared 2D canvas text-width measurement (returns null when canvas is unavailable). */
let canvas: HTMLCanvasElement | null = null

export function measureTextWidth(text: string, font: string): number | null {
  canvas ??= document.createElement("canvas")
  let context: CanvasRenderingContext2D | null = null
  try {
    context = canvas.getContext("2d")
  } catch {
    // no canvas (test DOMs)
  }
  if (!context) return null
  context.font = font
  return context.measureText(text).width
}
