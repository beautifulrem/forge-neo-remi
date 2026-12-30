/** Full-screen image viewer over session results: wheel/pinch zoom, pan, keyboard/gamepad/swipe navigation, and live preview. */
import { Dialog } from "@base-ui/react/dialog"
import { type CSSProperties, type ReactNode, useCallback, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { useClientOption } from "@/api/app-options"
import { api } from "@/api/endpoints"
import type { FormTab } from "@/api/types"
import { ChevronLeft, ChevronRight, Grid2x2, Maximize, Minimize, X } from "@/components/icons"
import { Button } from "@/components/ui/button"
import { renderModalPopup } from "@/components/ui/modal-inert"
import { type BackdropMode, backdropSurface, nextBackdrop } from "@/features/compare/backdrop-modes"
import { BackdropPicker } from "@/features/compare/BackdropPicker"
import { downloadFile } from "@/features/gallery/files"
import type { ResultItem } from "@/features/gallery/session-store"
import { ResultActions } from "@/features/send-to/ResultActions"
import { useElementSize } from "@/lib/use-element-width"
import { cn } from "@/lib/utils"
import { ON_BACKDROP, ON_BACKDROP_PRESSED } from "./tone"
import {
  clampPan,
  fitScale,
  initialView,
  pinchView,
  type Point,
  type Size,
  useGamepadNavigation,
  useWheelNavigation,
  type ViewerAction,
  viewerAction,
  type ViewState,
  wheelFactor,
  zoomAt,
} from "./zoom"

type LightboxProps = {
  open: boolean
  onOpenChange: (open: boolean) => void
  items: readonly ResultItem[]
  current: string | null
  onNavigate: (key: string) => void
  live?: string | null
  tab: FormTab
  aside?: (item: ResultItem) => ReactNode
  upscalable?: boolean
}

const ZOOM_STEP = 1.25
const NAV_BTN_CLASS =
  "dark absolute top-1/2 -translate-y-1/2 rounded-full bg-black/35 text-white opacity-(--lightbox-dim) transition-opacity hover:bg-black/55 hover:text-white dark:hover:bg-black/55 hover:opacity-100 focus-visible:opacity-100"

export function Lightbox({ open, onOpenChange, items, current, onNavigate, live, tab, aside, upscalable = false }: LightboxProps) {
  const { t } = useTranslation()
  const zoomedByDefault = useClientOption("js_modal_lightbox_initially_zoomed")
  const gamepad = useClientOption("js_modal_lightbox_gamepad")
  const gamepadRepeat = useClientOption("js_modal_lightbox_gamepad_repeat")
  const toolbarOpacity = useClientOption("sd_webui_modal_lightbox_toolbar_opacity")
  const iconOpacity = useClientOption("sd_webui_modal_lightbox_icon_opacity")
  const dim = (o: number) => ({ "--lightbox-dim": String(Math.min(1, Math.max(0, o))) }) as CSSProperties

  const [viewport, setViewport] = useState<HTMLDivElement | null>(null)
  const stage = useRef<HTMLDivElement | null>(null)
  const stageRef = useCallback((node: HTMLDivElement | null) => {
    stage.current = node
    setViewport(node)
  }, [])
  const viewportSize = useElementSize(viewport)
  const [loaded, setLoaded] = useState<{ key: string | undefined; size: Size } | null>(null)
  const [viewOverride, setViewOverride] = useState<{ key: string | null; view: ViewState } | null>(null)
  const [tiledKey, setTiledKey] = useState<string | undefined>(undefined)
  const [backdrop, setBackdrop] = useState<BackdropMode>("checker")
  const pointers = useRef(new Map<number, Point>())
  const gesture = useRef<{ view: ViewState; from: Map<number, Point> } | null>(null)
  const [dragging, setDragging] = useState(false)

  const index = Math.max(0, items.findIndex((i) => i.key === current))
  const item = items[index] ?? null
  const src = live ?? (item ? api.fileUrl(item.fileId) : null)
  const imageKey = live ? "live" : item?.key
  const natural = loaded && loaded.key === imageKey ? loaded.size : null
  const viewKey = natural && viewportSize.width > 0 ? `${imageKey}:${natural.width}x${natural.height}:${viewportSize.width}x${viewportSize.height}` : null
  const view = viewOverride?.key === viewKey ? viewOverride.view : natural && viewportSize.width > 0 ? initialView(natural, viewportSize, zoomedByDefault) : { scale: 1, x: 0, y: 0 }
  const setView = (next: ViewState) => setViewOverride({ key: viewKey, view: next })
  const tiled = tiledKey === imageKey
  const setTiled = (next: boolean | ((v: boolean) => boolean)) => {
    const on = typeof next === "function" ? next(tiled) : next
    setTiledKey(on ? imageKey : undefined)
  }
  const fitted = natural ? fitScale(natural, viewportSize) : 1
  const isFitted = Math.abs(view.scale - fitted) < 1e-3

  const go = (delta: number) => {
    if (items.length === 0 || live) return
    const next = items[(index + delta + items.length) % items.length]
    if (next) onNavigate(next.key)
  }
  useGamepadNavigation(open && gamepad, gamepadRepeat, go)
  const wheelNavigate = useWheelNavigation(gamepadRepeat, go)
  const setClamped = (next: ViewState) => setView(natural ? clampPan(next, natural, viewportSize) : next)
  const zoomBy = (factor: number) => setClamped(zoomAt(view, factor))
  const toggleZoom = () => setView(isFitted ? { scale: 1, x: 0, y: 0 } : { scale: fitted, x: 0, y: 0 })

  const onKeyDown = (event: React.KeyboardEvent) => {
    if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey) return
    if (!event.currentTarget.contains(event.target as Node)) return
    const actions: Record<ViewerAction, () => void> = {
      previous: () => go(-1),
      next: () => go(1),
      first: () => items[0] && onNavigate(items[0].key),
      last: () => items.at(-1) && onNavigate(items.at(-1)!.key),
      download: () => item && downloadFile(item.fileId),
      "zoom-in": () => zoomBy(ZOOM_STEP),
      "zoom-out": () => zoomBy(1 / ZOOM_STEP),
      fit: () => setView({ scale: fitted, x: 0, y: 0 }),
      "actual-size": () => setView({ scale: 1, x: 0, y: 0 }),
      tile: () => setTiled((v) => !v),
      backdrop: () => setBackdrop((v) => nextBackdrop(v)),
    }
    const action = viewerAction(event.key)
    if (action) {
      event.preventDefault()
      actions[action]()
    }
  }

  const relative = (event: { clientX: number; clientY: number }) => {
    const rect = viewport?.getBoundingClientRect()
    return rect ? { x: event.clientX - rect.left - rect.width / 2, y: event.clientY - rect.top - rect.height / 2 } : { x: 0, y: 0 }
  }

  const endPointer = (id: number) => {
    pointers.current.delete(id)
    gesture.current = pointers.current.size > 0 ? { view, from: new Map(pointers.current) } : null
    setDragging(pointers.current.size > 0)
  }

  const surface = backdropSurface(backdrop)
  const transform = `translate(-50%, -50%) translate(${view.x}px, ${view.y}px) scale(${view.scale})`

  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Backdrop data-slot="viewer-backdrop" className="fixed inset-0 z-50 bg-[oklch(0.1_0_0)] duration-150 data-closed:animate-out data-closed:fade-out-0 data-open:animate-in data-open:fade-in-0" />
        <Dialog.Popup
          render={renderModalPopup}
          aria-label={t("Image viewer")}
          onKeyDown={onKeyDown}
          initialFocus={stage}
          className="fixed inset-0 z-50 flex flex-col [--checker-canvas:var(--canvas)] [--checker-square:var(--muted)] pt-[env(safe-area-inset-top)] pr-[env(safe-area-inset-right)] pb-[env(safe-area-inset-bottom)] pl-[env(safe-area-inset-left)] text-white outline-none duration-150 data-closed:animate-out data-closed:fade-out-0 data-open:animate-in data-open:fade-in-0"
        >
          <Dialog.Title className="sr-only">{t("Image viewer")}</Dialog.Title>
          <div
            style={dim(toolbarOpacity)}
            className="dark @container/actions flex h-12 shrink-0 items-center gap-1.5 bg-gradient-to-b from-black/60 to-transparent px-2 opacity-(--lightbox-dim) transition-opacity focus-within:opacity-100 hover:opacity-100 sm:gap-2 sm:px-3"
          >
            <span className="min-w-0 truncate text-sm whitespace-nowrap text-white/75 tabular-nums">
              <span className={live ? undefined : "sr-only @[28rem]/actions:not-sr-only"} aria-live="polite">
                {live ? t("Live preview") : items.length > 0 ? t("{{index}} of {{count}}", { index: index + 1, count: items.length }) : ""}
              </span>
              {!live && items.length > 0 ? (
                <span aria-hidden="true" className="@[28rem]/actions:hidden">
                  {index + 1} / {items.length}
                </span>
              ) : null}
            </span>
            {natural ? (
              <span className="hidden gap-3 text-xs text-white/50 tabular-nums sm:inline-flex">
                <span>{natural.width} × {natural.height}</span>
                <span>{Math.round(view.scale * 100)}%</span>
              </span>
            ) : null}
            <div className="ml-auto flex shrink-0 items-center gap-0.5">
              {!live ? <ResultActions item={item} tab={tab} tone="light" removable={false} upscalable={upscalable} collapsible onSent={() => onOpenChange(false)} /> : null}
              <BackdropPicker value={backdrop} onChange={setBackdrop} tone="light" className="mx-1 hidden sm:inline-flex" />
              <Button variant="ghost" size="icon-sm" aria-pressed={tiled} aria-label={t("Tile preview")} aria-keyshortcuts="T" className={cn(ON_BACKDROP, ON_BACKDROP_PRESSED)} onClick={() => setTiled((v) => !v)}>
                <Grid2x2 />
              </Button>
              <Button variant="ghost" size="icon-sm" aria-label={isFitted ? t("Actual size") : t("Fit to screen")} className={ON_BACKDROP} onClick={toggleZoom}>
                {isFitted ? <Maximize /> : <Minimize />}
              </Button>
              <Dialog.Close render={<Button variant="ghost" size="icon-sm" aria-label={t("Close")} className={ON_BACKDROP} />}>
                <X />
              </Dialog.Close>
            </div>
          </div>

          <div className="flex min-h-0 flex-1 flex-col lg:flex-row">
            <div
              ref={stageRef}
              tabIndex={-1}
              className={cn("relative min-h-0 flex-1 touch-none overflow-hidden outline-none select-none", dragging ? "cursor-grabbing" : "cursor-grab")}
              onWheel={(e) => {
                if (wheelNavigate(e)) return
                setClamped(zoomAt(view, wheelFactor(e.deltaY, e.deltaMode), relative(e)))
              }}
              onDoubleClick={toggleZoom}
              onPointerDown={(e) => {
                if (e.button !== 0) return
                e.currentTarget.setPointerCapture?.(e.pointerId)
                pointers.current.set(e.pointerId, relative(e))
                gesture.current = { view, from: new Map(pointers.current) }
                setDragging(true)
              }}
              onPointerMove={(e) => {
                const start = gesture.current
                if (!start || !pointers.current.has(e.pointerId)) return
                pointers.current.set(e.pointerId, relative(e))
                const ids = [...start.from.keys()].slice(0, 2)
                const from = ids.map((id) => start.from.get(id)!)
                const to = ids.map((id) => pointers.current.get(id) ?? start.from.get(id)!)
                if (from.length === 2) setClamped(pinchView(start.view, [from[0]!, from[1]!], [to[0]!, to[1]!]))
                else if (from.length === 1) setClamped({ ...start.view, x: start.view.x + to[0]!.x - from[0]!.x, y: start.view.y + to[0]!.y - from[0]!.y })
              }}
              onPointerUp={(e) => endPointer(e.pointerId)}
              onPointerCancel={(e) => endPointer(e.pointerId)}
              onAuxClick={(e) => {
                if (e.button === 1 && item && !live) window.open(api.fileUrl(item.fileId), "_blank", "noopener")
              }}
            >
              {src && tiled ? (
                <div
                  aria-hidden
                  data-backdrop={backdrop}
                  className={cn("absolute inset-0", surface.className)}
                  style={{
                    ...surface.style,
                    backgroundImage: backdrop === "checker" ? `url("${src}"), var(--tw-bg-image)` : `url("${src}")`,
                    backgroundRepeat: "repeat",
                    backgroundPosition: "center",
                    backgroundSize: natural ? `${natural.width * view.scale}px` : undefined,
                  }}
                />
              ) : null}
              {src && natural && !tiled ? (
                <div
                  aria-hidden
                  data-backdrop={backdrop}
                  className={cn("pointer-events-none absolute top-1/2 left-1/2 origin-center", surface.className)}
                  style={{ ...surface.style, width: natural.width, height: natural.height, transform }}
                />
              ) : null}
              {src ? (
                <img
                  key={imageKey}
                  src={src}
                  alt={live ? t("Live preview") : t("Generated image")}
                  draggable={false}
                  onLoad={(e) => {
                    const { naturalWidth: width, naturalHeight: height } = e.currentTarget
                    setLoaded((prev) =>
                      prev && prev.key === imageKey && prev.size.width === width && prev.size.height === height ? prev : { key: imageKey, size: { width, height } },
                    )
                  }}
                  className={cn("absolute top-1/2 left-1/2 max-w-none origin-center", (tiled || !natural) && "opacity-0")}
                  style={{ width: natural?.width, height: natural?.height, transform, imageRendering: view.scale > 2 ? "pixelated" : undefined }}
                />
              ) : (
                <p className="absolute inset-0 grid place-items-center text-sm text-white/60">{t("No image")}</p>
              )}
              {!live && items.length > 1 ? (
                <>
                  <Button
                    variant="ghost"
                    size="icon-lg"
                    aria-label={t("Previous image")}
                    aria-keyshortcuts="ArrowLeft"
                    onPointerDown={(e) => e.stopPropagation()}
                    onClick={() => go(-1)}
                    style={dim(iconOpacity)}
                    className={cn("dark left-2", NAV_BTN_CLASS)}
                  >
                    <ChevronLeft />
                  </Button>
                  <Button
                    variant="ghost"
                    size="icon-lg"
                    aria-label={t("Next image")}
                    aria-keyshortcuts="ArrowRight"
                    onPointerDown={(e) => e.stopPropagation()}
                    onClick={() => go(1)}
                    style={dim(iconOpacity)}
                    className={cn("dark right-2", NAV_BTN_CLASS)}
                  >
                    <ChevronRight />
                  </Button>
                </>
              ) : null}
            </div>
            {aside && item && !live ? (
              <aside aria-label={t("Image details")} className="dark max-h-[40%] shrink-0 overflow-y-auto border-t border-white/10 bg-black/40 p-3 lg:max-h-none lg:w-80 lg:border-t-0 lg:border-l xl:w-96">
                {aside(item)}
              </aside>
            ) : null}
          </div>
        </Dialog.Popup>
      </Dialog.Portal>
    </Dialog.Root>
  )
}
