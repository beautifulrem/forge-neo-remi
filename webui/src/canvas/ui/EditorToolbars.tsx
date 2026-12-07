/** Floating tool rail, tool options, status badges, zoom/history bar, image bar, and shortcuts popover. */
import { useRef } from "react"
import { useTranslation } from "react-i18next"
import {
  Brush,
  Eraser,
  Hand,
  ImageUp,
  Keyboard,
  Lasso,
  Loader2,
  Maximize2,
  Minimize2,
  Minus,
  PaintBucket,
  Pipette,
  Plus,
  Proportions,
  Redo2,
  Scan,
  SquareDashed,
  Undo2,
  X,
} from "@/components/icons"
import { Button } from "@/components/ui/button"
import { Kbd, KbdGroup } from "@/components/ui/kbd"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { isMac } from "@/lib/platform"
import { useKeyboardHints } from "@/lib/use-media-query"
import { useScrollFade } from "@/lib/use-scroll-fade"
import { cn } from "@/lib/utils"
import { type Command, shortcutList } from "../core/shortcuts"
import type { Tool } from "../state/tools"
import type { ImageEditorProps } from "../types"
import { Divider, Hint, IconButton, PANEL } from "./controls"
import { LayersPopover } from "./LayersPopover"
import { OptionsBar } from "./OptionsBar"
import { toolbarKeys } from "./use-editor-hotkeys"

const TOOLS: { tool: Tool; label: string; key: string; icon: typeof Brush }[] = [
  { tool: "brush", label: "Brush", key: "B", icon: Brush },
  { tool: "eraser", label: "Eraser", key: "E", icon: Eraser },
  { tool: "fill", label: "Fill", key: "G", icon: PaintBucket },
  { tool: "rect", label: "Rectangle", key: "M", icon: SquareDashed },
  { tool: "lasso", label: "Lasso", key: "L", icon: Lasso },
  { tool: "eyedropper", label: "Eyedropper", key: "I", icon: Pipette },
  { tool: "hand", label: "Hand", key: "H", icon: Hand },
]
const SHORTCUT_GROUPS = ["Tools", "Brush", "Edit", "View", "Candidates"] as const
const WORD_KEYS = new Set(["Space", "Wheel", "Drag", "Right drag"])

function ShortcutsPopover({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const { t } = useTranslation()
  const list = shortcutList(isMac())
  return (
    <Popover open={open} onOpenChange={onOpenChange}>
      <Hint label={t("Keyboard shortcuts")} keys={["?"]} disabled={open}>
        <PopoverTrigger render={<Button variant="ghost" size="icon-sm" aria-label={t("Keyboard shortcuts")} />}>
          <Keyboard />
        </PopoverTrigger>
      </Hint>
      <PopoverContent aria-label={t("Keyboard shortcuts")} side="top" align="end" className="max-h-[min(32rem,70vh,var(--available-height))] w-[min(34rem,calc(100vw-2rem))] overflow-y-auto">
        <h3 className="text-sm font-medium">{t("Keyboard shortcuts")}</h3>
        <div className="gap-x-6 sm:columns-2">
          {SHORTCUT_GROUPS.map((group) => (
            <section key={group} aria-label={t(group)} className="mb-3 flex break-inside-avoid flex-col gap-1 last:mb-0">
              <h4 className="text-xs font-medium text-muted-foreground">{t(group)}</h4>
              <dl className="flex flex-col gap-1">
                {list
                  .filter((i) => i.group === group)
                  .map((item) => (
                    <div key={`${item.label}-${item.keys.join("+")}`} className="flex items-center justify-between gap-3 text-sm">
                      <dt>{t(item.label)}</dt>
                      <dd>
                        <KbdGroup>{item.keys.map((k) => <Kbd key={k}>{WORD_KEYS.has(k) ? t(k) : k}</Kbd>)}</KbdGroup>
                      </dd>
                    </div>
                  ))}
              </dl>
            </section>
          ))}
        </div>
      </PopoverContent>
    </Popover>
  )
}

type EditorToolbarsProps = {
  editor: ImageEditorProps
  toolbarAlways: boolean
  paintable: boolean
  pickable: boolean
  tool: Tool
  kind: "mask" | "sketch" | null
  layerLabel: string | null
  touched: boolean
  pending: boolean
  canUndo: boolean
  canRedo: boolean
  scale: number
  width: number
  height: number
  mod: string
  maximized: boolean
  helpOpen: boolean
  frameLabel: string | null
  areaLabel: string | null
  onSelectTool: (tool: Tool) => void
  onCommand: (command: Command) => void
  onHelpOpenChange: (open: boolean) => void
  onFiles: (files: File[]) => void
  onRemove: () => void
  onMaximize: (maximized: boolean) => void
}

export function EditorToolbars(p: EditorToolbarsProps) {
  const { t } = useTranslation()
  const keyboardHints = useKeyboardHints()
  const imageBarRef = useRef<HTMLDivElement>(null)
  const imageBarFade = useScrollFade(imageBarRef, true)
  const replaceInput = useRef<HTMLInputElement>(null)
  const inpaint = p.editor.inpaint ?? null

  return (
    <div
      className={cn(
        "pointer-events-none absolute inset-0 z-20",
        !p.toolbarAlways && "opacity-0 transition-opacity duration-200 group-focus-within/editor:opacity-100 group-hover/editor:opacity-100 [@media(hover:none)]:opacity-100",
      )}
    >
      {p.paintable ? (
        <div
          role="toolbar"
          aria-label={t("Tools")}
          aria-orientation="vertical"
          onKeyDown={toolbarKeys("vertical")}
          className={cn(PANEL, "absolute top-2 left-2 flex max-h-[calc(100%-4.5rem)] flex-col items-center gap-0.5 overflow-y-auto p-1 [scrollbar-width:none]")}
        >
          {TOOLS.filter((item) => item.tool !== "eyedropper" || p.pickable).map(({ tool: value, label, key, icon: Icon }) => (
            <IconButton key={value} label={t(label)} keys={[key]} pressed={p.tool === value} onClick={() => p.onSelectTool(value)} side="right">
              <Icon />
            </IconButton>
          ))}
        </div>
      ) : null}

      {p.paintable && p.kind ? (
        <div className="absolute top-2 right-2 left-14 flex justify-start @2xl:justify-center">
          <OptionsBar
            tool={p.tool}
            kind={p.kind}
            fixedColor={p.editor.fixedColor}
            fixedSize={p.editor.fixedSize}
            fixedOpacity={p.editor.fixedOpacity}
            fixedSoftness={p.editor.fixedSoftness}
            canClear={p.touched}
            mod={p.mod}
            onInvert={() => p.onCommand({ type: "invert" })}
            onClear={() => p.onCommand({ type: "clear" })}
          />
        </div>
      ) : null}

      {p.editor.error ? (
        <p role="alert" className={cn(PANEL, "absolute top-14 left-1/2 max-w-[calc(100%-7rem)] -translate-x-1/2 px-3 py-1.5 text-sm text-destructive")}>
          {t(p.editor.error)}
        </p>
      ) : null}

      {p.frameLabel || p.areaLabel ? (
        <div className="absolute top-14 right-2 flex flex-col items-end gap-1" aria-live="polite">
          {p.frameLabel ? <span className={cn(PANEL, "rounded-lg px-2 py-1 text-xs tabular-nums")}>{p.frameLabel}</span> : null}
          {p.areaLabel ? <span className={cn(PANEL, "rounded-lg px-2 py-1 text-xs text-primary tabular-nums")}>{p.areaLabel}</span> : null}
        </div>
      ) : null}

      <div className="absolute inset-x-2 bottom-2 flex items-end justify-between gap-2">
        <div role="toolbar" aria-label={t("History and zoom")} data-toast-obstacle onKeyDown={toolbarKeys("horizontal")} className={cn(PANEL, "flex h-10 shrink-0 items-center gap-0.5 px-1")}>
          {p.paintable ? (
            <>
              <IconButton label={t("Undo")} keys={[p.mod, "Z"]} onClick={() => p.onCommand({ type: "undo" })} disabled={!p.canUndo}><Undo2 /></IconButton>
              <IconButton label={t("Redo")} keys={[p.mod, "Y"]} onClick={() => p.onCommand({ type: "redo" })} disabled={!p.canRedo}><Redo2 /></IconButton>
              <Divider />
            </>
          ) : null}
          <span className="hidden @md:contents">
            <IconButton label={t("Zoom out")} keys={["−"]} onClick={() => p.onCommand({ type: "zoom", direction: -1 })}><Minus /></IconButton>
          </span>
          <Hint label={t("Actual size")} keys={["1"]}>
            <Button variant="ghost" size="sm" className="w-14 px-1 tabular-nums" aria-label={t("Zoom {{percent}}%, show at actual size", { percent: Math.round(p.scale * 100) })} onClick={() => p.onCommand({ type: "actual" })}>
              {Math.round(p.scale * 100)}%
            </Button>
          </Hint>
          <span className="hidden @md:contents">
            <IconButton label={t("Zoom in")} keys={["+"]} onClick={() => p.onCommand({ type: "zoom", direction: 1 })}><Plus /></IconButton>
          </span>
          <IconButton label={t("Fit and center")} keys={["R"]} onClick={() => p.onCommand({ type: "fit" })}><Scan /></IconButton>
        </div>

        <div data-toast-obstacle className={cn(PANEL, "flex h-10 min-w-0")}>
          <div ref={imageBarRef} style={imageBarFade} role="toolbar" aria-label={t("Image")} onKeyDown={toolbarKeys("horizontal")} className="flex min-w-0 flex-1 scroll-px-1 items-center gap-0.5 overflow-x-auto rounded-[inherit] px-1 [scrollbar-width:none]">
            {p.pending ? (
              <span role="status" className="flex items-center gap-1.5 px-1.5 text-xs text-muted-foreground">
                <Loader2 className="size-3 animate-spin" aria-hidden />
                <span className="hidden @lg:inline">{t("Saving…")}</span>
              </span>
            ) : null}
            <span className="hidden px-1.5 text-xs text-muted-foreground tabular-nums @xl:inline">{p.width}×{p.height}</span>
            {p.editor.onUseImageSize ? (
              <IconButton label={t("Use the image size ({{width}}×{{height}})", { width: p.width, height: p.height })} onClick={() => p.editor.onUseImageSize?.({ width: p.width, height: p.height })}>
                <Proportions />
              </IconButton>
            ) : null}
            <LayersPopover layer={p.kind && p.layerLabel ? { kind: p.kind, label: p.layerLabel } : null} inpaint={Boolean(inpaint)} onlyMasked={Boolean(inpaint?.onlyMasked)} />
            {keyboardHints ? <ShortcutsPopover open={p.helpOpen} onOpenChange={p.onHelpOpenChange} /> : null}
            {p.editor.noUpload ? null : (
              <>
                <Divider />
                <IconButton label={t("Replace image")} onClick={() => replaceInput.current?.click()}><ImageUp /></IconButton>
                <input
                  ref={replaceInput}
                  type="file"
                  accept="image/*"
                  hidden
                  onChange={(e) => {
                    const files = Array.from(e.target.files ?? [])
                    e.target.value = ""
                    if (files.length > 0) p.onFiles(files)
                  }}
                />
                <IconButton label={t("Remove image")} onClick={p.onRemove}><X /></IconButton>
              </>
            )}
            <Divider />
            <IconButton label={p.maximized ? t("Exit full screen") : t("Edit in full screen")} keys={["F"]} onClick={() => p.onMaximize(!p.maximized)}>
              {p.maximized ? <Minimize2 /> : <Maximize2 />}
            </IconButton>
          </div>
        </div>
      </div>
    </div>
  )
}
