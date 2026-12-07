/**
 * Native 3-layer `<canvas>` view of an editor document (DPR-aware):
 *   0. `base`    — background image
 *   1. `paint`   — edited paint layer + in-progress stroke preview from scratch raster
 *   2. `overlay` — resize frame, "Only masked" inpaint area, active rectangle/lasso shape
 *
 * Layer opacity and the mask-blur preview are CSS on the paint canvas so they cost nothing per
 * frame. Input is handled on the host element (`interaction.ts`).
 */
import type { AspectFrame } from "../core/overlays"
import type { Rect, View } from "../core/geometry"
import { isEmptyRect } from "../core/geometry"
import type { EditorDocument } from "./document"

export type Overlays = {
  /** The target frame of the resize mode (while the size sliders move). */
  frame?: AspectFrame | null
  /** The area "Only masked" inpaints. */
  area?: Rect | null
  /** A rectangle / lasso being drawn: flat image points. */
  shape?: number[] | null
  shapeErase?: boolean
}

export type LayerStyle = {
  /** Paint layer shown (and its opacity). */
  visible: boolean
  opacity: number
  /** Background image shown. */
  imageVisible: boolean
  /** Mask blur preview, image px (0 = off). */
  blur: number
}

/** The default accent (`blue`, `--primary` in index.css) until the page's own is read. */
const ACCENT = "#255d8d"

const DIRTY_BASE = 1
const DIRTY_PAINT = 2
const DIRTY_OVERLAY = 4
const DIRTY_ALL = DIRTY_BASE | DIRTY_PAINT | DIRTY_OVERLAY

function makeLayerCanvas(): [HTMLCanvasElement, CanvasRenderingContext2D | null] {
  const canvas = document.createElement("canvas")
  canvas.style.position = "absolute"
  canvas.style.top = "0"
  canvas.style.left = "0"
  canvas.style.pointerEvents = "none"
  return [canvas, canvas.getContext("2d")]
}

export class Renderer {
  readonly element: HTMLDivElement
  private readonly doc: EditorDocument
  private readonly baseCanvas: HTMLCanvasElement
  private readonly baseCtx: CanvasRenderingContext2D | null
  private readonly paintCanvas: HTMLCanvasElement
  private readonly paintCtx: CanvasRenderingContext2D | null
  private readonly overlayCanvas: HTMLCanvasElement
  private readonly overlayCtx: CanvasRenderingContext2D | null
  private width = 1
  private height = 1
  private dpr = window.devicePixelRatio || 1
  private layerKey: string | null = null
  private view: View = { scale: 1, x: 0, y: 0 }
  private style: LayerStyle = { visible: true, opacity: 1, imageVisible: true, blur: 0 }
  private overlays: Overlays = {}
  private accent = ACCENT
  private dirty = 0
  private rafId: number | null = null
  private readonly unsubscribe: () => void
  private dprQuery: MediaQueryList | null = null
  private readonly onDpr = () => this.updatePixelRatio()

  constructor(doc: EditorDocument) {
    this.doc = doc
    this.element = document.createElement("div")
    this.element.style.position = "absolute"
    this.element.style.inset = "0"
    ;[this.baseCanvas, this.baseCtx] = makeLayerCanvas()
    ;[this.paintCanvas, this.paintCtx] = makeLayerCanvas()
    ;[this.overlayCanvas, this.overlayCtx] = makeLayerCanvas()
    this.element.append(this.baseCanvas, this.paintCanvas, this.overlayCanvas)
    this.resizeCanvases()

    this.unsubscribe = doc.subscribe((event) => {
      if (event.type === "background") this.schedule(DIRTY_ALL)
      else if ((event.type === "layer" || event.type === "preview") && event.key === this.layerKey) this.schedule(DIRTY_PAINT)
    })
    this.schedule(DIRTY_ALL)
    this.watchPixelRatio()
  }

  /** Puts the stage in `host` (a positioned element). */
  attach(host: HTMLElement) {
    host.append(this.element)
  }

  setSize(width: number, height: number) {
    const nextW = Math.max(1, Math.round(width))
    const nextH = Math.max(1, Math.round(height))
    if (nextW === this.width && nextH === this.height) return
    this.width = nextW
    this.height = nextH
    this.resizeCanvases()
    this.schedule(DIRTY_ALL)
  }

  setView(view: View) {
    this.view = view
    this.applyStyle()
    this.schedule(DIRTY_ALL)
  }

  /** Which document layer is shown (null: none). */
  setLayer(key: string | null) {
    if (key === this.layerKey) return
    this.layerKey = key
    this.schedule(DIRTY_PAINT)
  }

  setStyle(style: LayerStyle) {
    this.style = style
    this.baseCanvas.style.display = style.imageVisible ? "" : "none"
    this.applyStyle()
    this.schedule(DIRTY_BASE)
  }

  setOverlays(overlays: Overlays) {
    this.overlays = overlays
    this.schedule(DIRTY_OVERLAY)
  }

  /** The brand colour for overlays (a CSS colour the canvas understands). */
  setAccent(color: string) {
    this.accent = color || ACCENT
    this.schedule(DIRTY_OVERLAY)
  }

  redraw() {
    this.schedule(DIRTY_ALL)
  }

  private resizeCanvases() {
    const pw = Math.max(1, Math.round(this.width * this.dpr))
    const ph = Math.max(1, Math.round(this.height * this.dpr))
    const cssW = `${this.width}px`
    const cssH = `${this.height}px`
    for (const canvas of [this.baseCanvas, this.paintCanvas, this.overlayCanvas]) {
      if (canvas.width !== pw) canvas.width = pw
      if (canvas.height !== ph) canvas.height = ph
      canvas.style.width = cssW
      canvas.style.height = cssH
    }
  }

  private applyStyle() {
    this.paintCanvas.style.opacity = String(this.style.visible ? this.style.opacity : 0)
    const blur = this.style.blur * this.view.scale
    this.paintCanvas.style.filter = blur > 0.3 ? `blur(${blur.toFixed(2)}px)` : ""
  }

  private schedule(mask: number) {
    this.dirty |= mask
    if (this.rafId !== null) return
    this.rafId = requestAnimationFrame(() => {
      this.rafId = null
      this.flush()
    })
  }

  private prepare(ctx: CanvasRenderingContext2D | null, canvas: HTMLCanvasElement, smooth?: boolean): boolean {
    if (!ctx) return false
    ctx.setTransform(1, 0, 0, 1, 0, 0)
    ctx.clearRect(0, 0, canvas.width, canvas.height)
    const s = this.dpr * this.view.scale
    ctx.setTransform(s, 0, 0, s, this.dpr * this.view.x, this.dpr * this.view.y)
    if (smooth !== undefined) ctx.imageSmoothingEnabled = smooth
    return true
  }

  private flush() {
    const flags = this.dirty
    this.dirty = 0
    // Pixels stay crisp when zoomed in (inspecting a mask edge), smooth when zoomed out.
    const smooth = this.view.scale < 2

    if (flags & DIRTY_BASE) {
      if (this.prepare(this.baseCtx, this.baseCanvas, smooth) && this.style.imageVisible && this.doc.background) {
        this.baseCtx!.drawImage(this.doc.background, 0, 0, this.doc.width, this.doc.height)
      }
    }

    if (flags & DIRTY_PAINT) {
      if (this.prepare(this.paintCtx, this.paintCanvas, smooth)) {
        const ctx = this.paintCtx!
        const layer = this.layerKey ? this.doc.layer(this.layerKey) : null
        if (layer?.raster.source) ctx.drawImage(layer.raster.source, 0, 0, this.doc.width, this.doc.height)
        const preview = this.doc.preview
        const scratch = this.doc.scratchRaster?.source
        if (preview && preview.key === this.layerKey && scratch && !isEmptyRect(preview.rect)) {
          const { rect } = preview
          ctx.save()
          ctx.globalAlpha = preview.opacity
          ctx.globalCompositeOperation = preview.erase ? "destination-out" : "source-over"
          ctx.drawImage(scratch, rect.x, rect.y, rect.width, rect.height, rect.x, rect.y, rect.width, rect.height)
          ctx.restore()
        }
      }
    }

    if (flags & DIRTY_OVERLAY) {
      if (this.prepare(this.overlayCtx, this.overlayCanvas)) {
        this.drawOverlays(this.overlayCtx!)
      }
    }
  }

  private drawOverlays(ctx: CanvasRenderingContext2D) {
    const { frame, area, shape, shapeErase } = this.overlays
    const px = 1 / this.view.scale
    if (frame) this.drawFrame(ctx, frame, px)
    if (area && !isEmptyRect(area)) {
      ctx.save()
      ctx.lineWidth = 1.5 * px
      ctx.setLineDash([6 * px, 4 * px])
      ctx.strokeStyle = this.accent
      ctx.strokeRect(area.x, area.y, area.width, area.height)
      ctx.restore()
    }
    if (shape && shape.length >= 4) {
      ctx.save()
      ctx.beginPath()
      ctx.moveTo(shape[0]!, shape[1]!)
      for (let i = 2; i + 1 < shape.length; i += 2) ctx.lineTo(shape[i]!, shape[i + 1]!)
      ctx.closePath()
      ctx.fillStyle = shapeErase ? "rgba(255,255,255,0.12)" : `${this.accent}33`
      ctx.fill()
      ctx.shadowColor = "rgba(0, 0, 0, 0.6)"
      ctx.shadowBlur = 2 * this.dpr
      ctx.lineWidth = 1.5 * px
      ctx.setLineDash([5 * px, 4 * px])
      ctx.strokeStyle = shapeErase ? "#ffffff" : this.accent
      ctx.stroke()
      ctx.restore()
    }
  }

  /** The resize frame: dims what the target leaves out (crop) or adds (fill), dashed outline. */
  private drawFrame(ctx: CanvasRenderingContext2D, frame: AspectFrame, px: number) {
    const { width, height } = this.doc
    const { rect } = frame
    ctx.save()
    ctx.beginPath()
    if (frame.kind === "crop") {
      ctx.rect(0, 0, width, height)
      ctx.rect(rect.x, rect.y, rect.width, rect.height)
      ctx.fillStyle = "rgba(0, 0, 0, 0.5)"
      ctx.fill("evenodd")
    } else if (frame.kind === "fill") {
      ctx.rect(rect.x, rect.y, rect.width, rect.height)
      ctx.rect(0, 0, width, height)
      ctx.fillStyle = "rgba(127, 127, 127, 0.35)"
      ctx.fill("evenodd")
    }
    ctx.lineWidth = 1.5 * px
    ctx.setLineDash([6 * px, 4 * px])
    ctx.strokeStyle = "rgba(0, 0, 0, 0.6)"
    ctx.strokeRect(rect.x, rect.y, rect.width, rect.height)
    ctx.lineDashOffset = 5 * px
    ctx.strokeStyle = "#ffffff"
    ctx.strokeRect(rect.x, rect.y, rect.width, rect.height)
    ctx.restore()
  }

  private watchPixelRatio() {
    this.dprQuery?.removeEventListener("change", this.onDpr)
    if (typeof window.matchMedia !== "function") return
    this.dprQuery = window.matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`)
    this.dprQuery.addEventListener("change", this.onDpr)
  }

  /** Moved to a screen with another density: re-render every canvas at the new ratio. */
  private updatePixelRatio() {
    this.dpr = window.devicePixelRatio || 1
    this.resizeCanvases()
    this.applyStyle()
    this.schedule(DIRTY_ALL)
    this.watchPixelRatio()
  }

  destroy() {
    this.unsubscribe()
    this.dprQuery?.removeEventListener("change", this.onDpr)
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId)
      this.rafId = null
    }
    for (const canvas of [this.baseCanvas, this.paintCanvas, this.overlayCanvas]) {
      canvas.width = 0
      canvas.height = 0
    }
    this.element.remove()
  }
}
