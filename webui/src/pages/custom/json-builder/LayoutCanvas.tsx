/** Interactive layout canvas for JSON Builder (drag, resize, keyboard move, pan/zoom, background guide). */
import { CircleHelp, Eraser, Image as ImageIcon, ImagePlus, Maximize, ZoomIn, ZoomOut } from "@/components/icons"
import { type CSSProperties, type KeyboardEvent, type PointerEvent as ReactPointerEvent, type ReactNode, useEffect, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { api } from "@/api/endpoints"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { useFilePicker } from "@/components/use-file-picker"
import { selectedItem, useSession } from "@/features/gallery/session-store"
import { useElementSize } from "@/lib/use-element-width"
import { useMediaQuery } from "@/lib/use-media-query"
import { cn } from "@/lib/utils"
import { errorTextId } from "@/ui/a11y"
import { clampView, type EditableField, fitStage, type Item, itemColor, LABEL_NAMES, type Missing, missingMessageId, moveBox, RESET_VIEW, resizeBox, type View, ZOOM_STEP, zoomAbout } from "./model"
import { useBuilder } from "./store"

const INSET = 16
const ZOOM_STRIP = 36
const DRAG_THRESHOLD = 3
const CORNER_TICKS = ["top-0 left-0 border-t-[1.5px] border-l-[1.5px]", "top-0 right-0 border-t-[1.5px] border-r-[1.5px]", "bottom-0 left-0 border-b-[1.5px] border-l-[1.5px]", "bottom-0 right-0 border-b-[1.5px] border-r-[1.5px]"]

function track(start: { clientX: number; clientY: number }, move: (dx: number, dy: number) => void, end?: () => void) {
  const onMove = (e: PointerEvent) => move(e.clientX - start.clientX, e.clientY - start.clientY)
  const onUp = () => {
    window.removeEventListener("pointermove", onMove)
    window.removeEventListener("pointerup", onUp)
    window.removeEventListener("pointercancel", onUp)
    end?.()
  }
  window.addEventListener("pointermove", onMove)
  window.addEventListener("pointerup", onUp)
  window.addEventListener("pointercancel", onUp)
}

function ToolBtn({ label, disabled, onClick, children }: { label: string; disabled?: boolean; onClick: () => void; children: ReactNode }) {
  return (
    <Button size="icon-xs" variant="ghost" disabled={disabled} aria-label={label} title={label} onClick={onClick}>
      {children}
    </Button>
  )
}

function BoxView({
  item,
  index,
  stage,
  active,
  missing,
  onActivate,
  onEditField,
}: {
  item: Item
  index: number
  stage: HTMLElement | null
  active: boolean
  missing: ReadonlySet<Missing>
  onActivate: (id: number | null) => void
  onEditField: (field: EditableField) => void
}) {
  const { t } = useTranslation()
  const width = useBuilder((s) => s.width)
  const height = useBuilder((s) => s.height)
  const setBox = useBuilder((s) => s.setBox)
  const [dragging, setDragging] = useState(false)
  const [x1, y1, x2, y2] = item.bbox
  const color = itemColor(index)

  const pixelScale = () => {
    const r = stage?.getBoundingClientRect()
    return r && r.width > 0 && r.height > 0 ? { x: width / r.width, y: height / r.height } : null
  }

  const startPointer = (event: ReactPointerEvent, mode: "move" | "resize") => {
    const scale = pixelScale()
    if (!scale) return
    const from = item.bbox
    let moved = mode === "resize"
    if (moved) setDragging(true)
    track(
      event,
      (dx, dy) => {
        const px = dx * scale.x
        const py = dy * scale.y
        if (!moved) {
          if (Math.hypot(px, py) < DRAG_THRESHOLD) return
          moved = true
          setDragging(true)
        }
        setBox(item.id, (mode === "move" ? moveBox : resizeBox)(from, px, py, width, height))
      },
      () => setDragging(false),
    )
  }

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (e.target !== e.currentTarget) return
    const step = e.shiftKey ? 16 : 1
    const delta = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[e.key]
    if (!delta) return
    e.preventDefault()
    setBox(item.id, moveBox(item.bbox, delta[0]!, delta[1]!, width, height))
  }

  const field = (name: "caption" | "text") => {
    const invalid = missing.has(`item:${item.id}:${name}`)
    const value = item[name]
    return (
      <textarea
        aria-label={name === "caption" ? t("Box {{n}} caption", { n: index + 1 }) : t("Box {{n}} text", { n: index + 1 })}
        aria-invalid={invalid || undefined}
        aria-describedby={invalid ? errorTextId(missingMessageId(`item:${item.id}:${name}`)) : undefined}
        readOnly
        tabIndex={-1}
        spellCheck={false}
        placeholder={name === "caption" ? t("Caption") : t("Text to render")}
        value={value}
        onDoubleClick={() => onEditField({ kind: "item", id: item.id, field: name })}
        className={cn(
          "m-1.5 min-h-0 min-w-0 flex-1 resize-none overflow-hidden rounded-sm bg-background/50 px-1.5 py-0.5 leading-normal text-foreground outline-none placeholder:text-muted-foreground",
          "cursor-move text-[length:calc(0.875rem*var(--jb-text-scale))] select-none",
          !value && "wrap-normal",
          invalid && "ring-2 ring-destructive",
        )}
      />
    )
  }

  return (
    <div
      role="group"
      tabIndex={0}
      aria-label={t("Box {{n}}: {{label}}", { n: index + 1, label: t(LABEL_NAMES[item.label]) })}
      data-box={item.id}
      onFocus={() => onActivate(item.id)}
      onKeyDown={onKeyDown}
      onPointerDown={(e) => {
        if (e.button !== 0) return
        e.preventDefault()
        e.currentTarget.focus({ preventScroll: true })
        startPointer(e, "move")
      }}
      style={{
        left: `${(x1 / width) * 100}%`,
        top: `${(y1 / height) * 100}%`,
        width: `${((x2 - x1) / width) * 100}%`,
        height: `${((y2 - y1) / height) * 100}%`,
        borderColor: color,
        backgroundColor: `color-mix(in oklch, ${color} 14%, transparent)`,
      }}
      className={cn(
        "absolute flex min-h-5 min-w-5 touch-none flex-col overflow-hidden rounded-sm border-[1.5px] outline-none select-none cursor-move transition-[border-color,box-shadow] focus-visible:ring-3 focus-visible:ring-focus-ring",
        (active || dragging) && "z-10 ring-3 ring-primary/30",
        dragging && "shadow-lg",
      )}
    >
      <div className="flex-none truncate px-1.5 text-[length:calc(0.6875rem*var(--jb-text-scale))] leading-normal font-medium text-foreground" style={{ backgroundColor: `color-mix(in oklch, ${color} 28%, var(--background))` }} title={t(LABEL_NAMES[item.label])}>
        {t(LABEL_NAMES[item.label])}
      </div>
      {field("caption")}
      {item.label === "text" ? field("text") : null}
      <div
        aria-hidden
        className="absolute right-0 bottom-0 size-3.5 cursor-nwse-resize touch-none after:absolute after:right-0.75 after:bottom-0.75 after:size-2 after:rounded-br-[3px] after:border-r-2 after:border-b-2 after:border-primary after:opacity-60 hover:after:opacity-100"
        onPointerDown={(e) => {
          if (e.button !== 0) return
          e.stopPropagation()
          e.preventDefault()
          onActivate(item.id)
          startPointer(e, "resize")
        }}
      />
    </div>
  )
}

function HelpDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const { t } = useTranslation()
  const hints = [
    t("Each item is one region: pick its label, write a caption, drag the box to place it and its bottom-right corner to resize it. Arrow keys move the focused box, Shift for 16 px."),
    t("Double-click a caption or text field (here or in the list), or use its pencil button, to edit it in the field editor with prompt completions and styles."),
    t("Scroll to zoom, middle-drag (or drag the empty space while zoomed in) to pan, double-click the empty space to fit the canvas again."),
    t("The buttons at the top left put an image under the boxes as a drawing guide: a file or the selected session result. It is never saved or sent."),
    t("“Send to” compiles the draft into a tab’s prompt and size; “Load prompt…” or “Load from txt2img / img2img” read one back. “Extra” is appended on its own line after the JSON."),
  ]
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>{t("How to use the JSON Builder")}</DialogTitle>
          <DialogDescription>{t("A visual editor for MOSS-Image's structured prompts")}</DialogDescription>
        </DialogHeader>
        <ul className="flex list-disc flex-col gap-2 pl-5 text-sm text-foreground/85">
          {hints.map((hint, i) => (
            <li key={i}>{hint}</li>
          ))}
        </ul>
      </DialogContent>
    </Dialog>
  )
}

export function LayoutCanvas({
  activeId,
  onActivate,
  onEditField,
  missing,
  className,
}: {
  activeId: number | null
  onActivate: (id: number | null) => void
  onEditField: (field: EditableField) => void
  missing: ReadonlySet<Missing>
  className?: string
}) {
  const { t } = useTranslation()
  const width = useBuilder((s) => s.width)
  const height = useBuilder((s) => s.height)
  const items = useBuilder((s) => s.items)
  const selected = useSession(selectedItem)
  const [area, setArea] = useState<HTMLDivElement | null>(null)
  const [stage, setStage] = useState<HTMLDivElement | null>(null)
  const [help, setHelp] = useState(false)
  const [bg, setBg] = useState<string | null>(null)
  const ownedUrl = useRef<string | null>(null)

  const setBackground = (url: string | null, owned = false) => {
    if (ownedUrl.current) URL.revokeObjectURL(ownedUrl.current)
    ownedUrl.current = url && owned ? url : null
    setBg(url)
  }
  const bgPicker = useFilePicker((file) => setBackground(URL.createObjectURL(file), true), { accept: "image/*", testId: "json-builder-background" })
  useEffect(() => () => { if (ownedUrl.current) URL.revokeObjectURL(ownedUrl.current) }, [])

  const stacked = !useMediaQuery("(min-width: 64rem)")
  const areaSize = useElementSize(area)
  const inner = { width: areaSize.width - 2 * INSET, height: areaSize.height - 2 * INSET - (stacked ? ZOOM_STRIP : 0) }
  const fitted = fitStage(inner.width, inner.height, width / height)
  const sizeKey = `${width}x${height}@${areaSize.width}x${areaSize.height}`
  const [view, setView] = useState<View>(RESET_VIEW)
  const [viewKey, setViewKey] = useState(sizeKey)
  if (viewKey !== sizeKey) {
    setViewKey(sizeKey)
    setView(RESET_VIEW)
  }
  const [panning, setPanning] = useState(false)
  const latest = useRef({ inner, fitted })
  useEffect(() => { latest.current = { inner, fitted } })

  const zoom = (factor: number, x = 0, y = 0) => setView((v) => clampView(zoomAbout(v, x, y, factor), inner, fitted))

  useEffect(() => {
    if (!area) return
    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      const { inner, fitted } = latest.current
      const r = area.getBoundingClientRect()
      setView((v) => clampView(zoomAbout(v, e.clientX - (r.left + r.width / 2), e.clientY - (r.top + r.height / 2), e.deltaY < 0 ? ZOOM_STEP : 1 / ZOOM_STEP), inner, fitted))
    }
    area.addEventListener("wheel", onWheel, { passive: false })
    return () => area.removeEventListener("wheel", onWheel)
  }, [area])

  const onBackground = (target: EventTarget) => target === area || target === stage

  return (
    <div
      ref={setArea}
      data-testid="json-builder-canvas"
      className={cn("relative flex min-h-0 min-w-0 items-center justify-center overflow-hidden rounded-md bg-canvas", stacked && "pb-9", panning && "cursor-grabbing", className)}
      style={stacked && areaSize.width > 0 ? { height: Math.round(((areaSize.width - 2 * INSET) * height) / width + 2 * INSET + ZOOM_STRIP) } : undefined}
      onPointerDown={(e) => {
        if (e.button === 1 || (e.button === 0 && view.scale > 1 && onBackground(e.target))) {
          e.preventDefault()
          const from = view
          setPanning(true)
          track(e, (dx, dy) => setView(clampView({ ...from, panX: from.panX + dx, panY: from.panY + dy }, inner, fitted)), () => setPanning(false))
        } else if (e.button === 0 && onBackground(e.target)) {
          onActivate(null)
        }
      }}
      onDoubleClick={(e) => { if (onBackground(e.target)) setView(RESET_VIEW) }}
    >
      <div
        ref={setStage}
        className={cn("relative shrink-0 overflow-hidden border border-border bg-muted/35", view.scale > 1 && !panning && "cursor-grab")}
        style={
          {
            width: fitted.width,
            height: fitted.height,
            transform: `translate(${view.panX}px, ${view.panY}px) scale(${view.scale})`,
            "--jb-text-scale": String(1 / Math.max(1, view.scale)),
            backgroundImage: "linear-gradient(to right, color-mix(in oklch, var(--border) 65%, transparent) 1px, transparent 1px), linear-gradient(to bottom, color-mix(in oklch, var(--border) 65%, transparent) 1px, transparent 1px)",
            backgroundSize: "16px 16px",
          } as CSSProperties
        }
      >
        {CORNER_TICKS.map((cls) => <span key={cls} aria-hidden className={cn("pointer-events-none absolute size-2.5 border-foreground/35", cls)} />)}
        {bg ? (
          <img
            src={bg}
            alt=""
            aria-hidden
            className="pointer-events-none absolute inset-0 size-full object-fill"
            onError={() => {
              setBackground(null)
              toast.error(t("Could not load the background image"))
            }}
          />
        ) : null}
        {items.map((item, index) => (
          <BoxView key={item.id} item={item} index={index} stage={stage} active={item.id === activeId} missing={missing} onActivate={onActivate} onEditField={onEditField} />
        ))}
      </div>
      <div className="absolute top-2 left-2 flex items-center gap-0.5 rounded-lg bg-popover p-0.5 shadow-sm">
        <ToolBtn label={t("Use the selected result as background")} disabled={!selected} onClick={() => selected && setBackground(api.fileUrl(selected.fileId))}>
          <ImageIcon aria-hidden />
        </ToolBtn>
        <ToolBtn label={t("Load a background image")} onClick={bgPicker.open}>
          <ImagePlus aria-hidden />
        </ToolBtn>
        <ToolBtn label={t("Clear the background")} disabled={!bg} onClick={() => setBackground(null)}>
          <Eraser aria-hidden />
        </ToolBtn>
      </div>
      {bgPicker.input}
      <div className="absolute right-2 bottom-2 flex items-center gap-0.5 rounded-lg bg-popover p-0.5 shadow-sm">
        <span className="px-1.5 font-mono text-xs text-muted-foreground tabular-nums">
          {width} × {height}
        </span>
        <span aria-hidden className="h-4 w-px bg-border" />
        <ToolBtn label={t("Zoom out")} onClick={() => zoom(1 / ZOOM_STEP)}>
          <ZoomOut aria-hidden />
        </ToolBtn>
        <span className="w-10 text-center font-mono text-xs text-muted-foreground tabular-nums">{Math.round(view.scale * 100)}%</span>
        <ToolBtn label={t("Zoom in")} onClick={() => zoom(ZOOM_STEP)}>
          <ZoomIn aria-hidden />
        </ToolBtn>
        <ToolBtn label={t("Fit to screen")} onClick={() => setView(RESET_VIEW)}>
          <Maximize aria-hidden />
        </ToolBtn>
        <span aria-hidden className="h-4 w-px bg-border" />
        <ToolBtn label={t("How to use the JSON Builder")} onClick={() => setHelp(true)}>
          <CircleHelp aria-hidden />
        </ToolBtn>
      </div>
      <HelpDialog open={help} onOpenChange={setHelp} />
    </div>
  )
}
