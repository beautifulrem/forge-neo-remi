import { afterEach, describe, expect, it, vi } from "vitest"
import { createMemoryRaster } from "@/test/memory-raster"
import { EditorDocument } from "./document"
import { Renderer } from "./renderer"

function mock2dContext() {
  const calls: string[] = []
  const ctx = {
    setTransform: vi.fn((...args) => calls.push(`setTransform:${args.join(",")}`)),
    clearRect: vi.fn(() => calls.push("clearRect")),
    drawImage: vi.fn(() => calls.push("drawImage")),
    save: vi.fn(),
    restore: vi.fn(),
    beginPath: vi.fn(),
    rect: vi.fn(),
    moveTo: vi.fn(),
    lineTo: vi.fn(),
    closePath: vi.fn(),
    fill: vi.fn(),
    stroke: vi.fn(),
    strokeRect: vi.fn(),
    setLineDash: vi.fn(),
    imageSmoothingEnabled: true,
    globalAlpha: 1,
    globalCompositeOperation: "source-over",
    lineWidth: 1,
    lineDashOffset: 0,
    strokeStyle: "",
    fillStyle: "",
    shadowColor: "",
    shadowBlur: 0,
  }
  return { ctx, calls }
}

describe("Renderer (native 3-layer canvas)", () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it("mounts three canvases (base, paint, overlay), coalesces rAF redraws, applies paint CSS style, and draws overlays", () => {
    const rafQueue: FrameRequestCallback[] = []
    vi.spyOn(window, "requestAnimationFrame").mockImplementation((cb) => {
      rafQueue.push(cb)
      return rafQueue.length
    })
    vi.spyOn(window, "cancelAnimationFrame").mockImplementation(() => {})

    const ctxs = [mock2dContext(), mock2dContext(), mock2dContext()]
    let idx = 0
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockImplementation(() => ctxs[idx++]!.ctx as unknown as CanvasRenderingContext2D)

    const doc = new EditorDocument({
      createRaster: createMemoryRaster,
      sync: { encode: async () => new Blob(), upload: async () => "id", delay: 10 },
    })
    doc.setBackground(null, { width: 128, height: 128 }, "bg")
    const host = document.createElement("div")
    const renderer = new Renderer(doc)
    renderer.attach(host)

    const canvases = host.querySelectorAll("canvas")
    expect(canvases).toHaveLength(3)

    renderer.setSize(320, 240)
    renderer.setView({ scale: 2, x: 10, y: 20 })
    renderer.setLayer("mask")
    renderer.setStyle({ visible: true, opacity: 0.7, imageVisible: false, blur: 4 })
    renderer.setAccent("#ff0000")
    renderer.setOverlays({
      frame: { kind: "crop", rect: { x: 8, y: 8, width: 64, height: 64 } },
      area: { x: 0, y: 0, width: 32, height: 32 },
      shape: [0, 0, 20, 0, 20, 20],
      shapeErase: false,
    })

    // All synchronous state updates coalesce into one pending rAF
    expect(rafQueue).toHaveLength(1)
    rafQueue.shift()!(16)

    // Base hidden, paint styled via CSS
    expect(canvases[0]!.style.display).toBe("none")
    expect(canvases[1]!.style.opacity).toBe("0.7")
    expect(canvases[1]!.style.filter).toBe("blur(8px)")

    // Overlay drew frame, area, and shape
    expect(ctxs[2]!.ctx.strokeRect).toHaveBeenCalled()
    expect(ctxs[2]!.ctx.fill).toHaveBeenCalled()
    expect(ctxs[2]!.ctx.stroke).toHaveBeenCalled()

    // Test fill-mode frame & erase shape + destroy cancellation
    renderer.setOverlays({
      frame: { kind: "fill", rect: { x: -10, y: 0, width: 148, height: 128 } },
      shape: [0, 0, 10, 10, 0, 10],
      shapeErase: true,
    })
    renderer.redraw()
    rafQueue.shift()!(32)

    renderer.redraw()
    renderer.destroy()
    expect(host.querySelectorAll("canvas")).toHaveLength(0)
  })
})
