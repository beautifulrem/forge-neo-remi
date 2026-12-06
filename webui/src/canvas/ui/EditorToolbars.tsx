/** Floating tool rail, tool options, status badges, zoom/history bar, and image bar for `EditorBody`. */
import {
  Brush,
  Eraser,
  Hand,
  ImageUp,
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
import { useRef } from "react"
import { useTranslation } from "react-i18next"
import { Button } from "@/components/ui/button"
import { useKeyboardHints } from "@/lib/use-media-query"
import { useScrollFade } from "@/lib/use-scroll-fade"
import { cn } from "@/lib/utils"
import type { Command } from "../core/shortcuts"
import type { Tool } from "../state/tools"
import type { ImageEditorProps } from "../types"
import { toolbarKeys } from "./a11y"
import { Divider, Hint, IconButton, PANEL } from "./controls"
import { LayersPopover } from "./LayersPopover"
import { OptionsBar } from "./OptionsBar"
import { ShortcutsPopover } from "./ShortcutsPopover"

const TOOLS: { tool: Tool; label: string; key: string; icon: typeof Brush }[] = [
  { tool: "brush", label: "Brush", key: "B", icon: Brush },
  { tool: "eraser", label: "Eraser", key: "E", icon: Eraser },
  { tool: "fill", label: "Fill", key: "G", icon: PaintBucket },
  { tool: "rect", label: "Rectangle", key: "M", icon: SquareDashed },
  { tool: "lasso", label: "Lasso", key: "L", icon: Lasso },
  { tool: "eyedropper", label: "Eyedropper", key: "I", icon: Pipette },
  { tool: "hand", label: "Hand", key: "H", icon: Hand },
]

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

export function EditorToolbars({
  editor,
  toolbarAlways,
  paintable,
  pickable,
  tool,
  kind,
  layerLabel,
  touched,
  pending,
  canUndo,
  canRedo,
  scale,
  width,
  height,
  mod,
  maximized,
  helpOpen,
  frameLabel,
  areaLabel,
  onSelectTool,
  onCommand,
  onHelpOpenChange,
  onFiles,
  onRemove,
  onMaximize,
}: EditorToolbarsProps) {
  const { t } = useTranslation()
  const keyboardHints = useKeyboardHints()
  // a narrow editor scrolls the image toolbar: fade the cut edge (it mounts with the image)
  const imageBarRef = useRef<HTMLDivElement>(null)
  const imageBarFade = useScrollFade(imageBarRef, true)
  const inpaint = editor.inpaint ?? null

  return (
    <div
      className={cn(
        "pointer-events-none absolute inset-0 z-20",
        !toolbarAlways &&
          "opacity-0 transition-opacity duration-200 group-focus-within/editor:opacity-100 group-hover/editor:opacity-100 [@media(hover:none)]:opacity-100",
      )}
    >
      {paintable ? (
        <div
          role="toolbar"
          aria-label={t("Tools")}
          aria-orientation="vertical"
          onKeyDown={toolbarKeys("vertical")}
          className={cn(PANEL, "absolute top-2 left-2 flex max-h-[calc(100%-4.5rem)] flex-col items-center gap-0.5 overflow-y-auto p-1 [scrollbar-width:none]")}
        >
          {TOOLS.filter((item) => item.tool !== "eyedropper" || pickable).map(({ tool: value, label, key, icon: Icon }) => (
            <IconButton key={value} label={t(label)} keys={[key]} pressed={tool === value} onClick={() => onSelectTool(value)} side="right">
              <Icon />
            </IconButton>
          ))}
        </div>
      ) : null}

      {paintable && kind ? (
        <div className="absolute top-2 right-2 left-14 flex justify-start @2xl:justify-center">
          <OptionsBar
            tool={tool}
            kind={kind}
            fixedColor={editor.fixedColor}
            fixedSize={editor.fixedSize}
            fixedOpacity={editor.fixedOpacity}
            fixedSoftness={editor.fixedSoftness}
            canClear={touched}
            mod={mod}
            onInvert={() => onCommand({ type: "invert" })}
            onClear={() => onCommand({ type: "clear" })}
          />
        </div>
      ) : null}

      {editor.error ? (
        <p role="alert" className={cn(PANEL, "absolute top-14 left-1/2 max-w-[calc(100%-7rem)] -translate-x-1/2 px-3 py-1.5 text-sm text-destructive")}>
          {t(editor.error)}
        </p>
      ) : null}

      {frameLabel || areaLabel ? (
        <div className="absolute top-14 right-2 flex flex-col items-end gap-1" aria-live="polite">
          {frameLabel ? <span className={cn(PANEL, "rounded-lg px-2 py-1 text-xs tabular-nums")}>{frameLabel}</span> : null}
          {areaLabel ? <span className={cn(PANEL, "rounded-lg px-2 py-1 text-xs text-primary tabular-nums")}>{areaLabel}</span> : null}
        </div>
      ) : null}

      <div className="absolute inset-x-2 bottom-2 flex items-end justify-between gap-2">
        <div role="toolbar" aria-label={t("History and zoom")} data-toast-obstacle onKeyDown={toolbarKeys("horizontal")} className={cn(PANEL, "flex h-10 shrink-0 items-center gap-0.5 px-1")}>
          {paintable ? (
            <>
              <IconButton label={t("Undo")} keys={[mod, "Z"]} onClick={() => onCommand({ type: "undo" })} disabled={!canUndo}>
                <Undo2 />
              </IconButton>
              <IconButton label={t("Redo")} keys={[mod, "Y"]} onClick={() => onCommand({ type: "redo" })} disabled={!canRedo}>
                <Redo2 />
              </IconButton>
              <Divider />
            </>
          ) : null}
          <span className="hidden @md:contents">
            <IconButton label={t("Zoom out")} keys={["−"]} onClick={() => onCommand({ type: "zoom", direction: -1 })}>
              <Minus />
            </IconButton>
          </span>
          <Hint label={t("Actual size")} keys={["1"]}>
            <Button
              variant="ghost"
              size="sm"
              className="w-14 px-1 tabular-nums"
              aria-label={t("Zoom {{percent}}%, show at actual size", { percent: Math.round(scale * 100) })}
              onClick={() => onCommand({ type: "actual" })}
            >
              {Math.round(scale * 100)}%
            </Button>
          </Hint>
          <span className="hidden @md:contents">
            <IconButton label={t("Zoom in")} keys={["+"]} onClick={() => onCommand({ type: "zoom", direction: 1 })}>
              <Plus />
            </IconButton>
          </span>
          <IconButton label={t("Fit and center")} keys={["R"]} onClick={() => onCommand({ type: "fit" })}>
            <Scan />
          </IconButton>
        </div>

        {/* narrower than both toolbars (about 385 px with a keyboard's shortcuts button), this one scrolls, as the tool options do */}
        <div data-toast-obstacle className={cn(PANEL, "flex h-10 min-w-0")}>
          <div
            ref={imageBarRef}
            style={imageBarFade}
            role="toolbar"
            aria-label={t("Image")}
            onKeyDown={toolbarKeys("horizontal")}
            className="flex min-w-0 flex-1 scroll-px-1 items-center gap-0.5 overflow-x-auto rounded-[inherit] px-1 [scrollbar-width:none]"
          >
            {pending ? (
              <span role="status" className="flex items-center gap-1.5 px-1.5 text-xs text-muted-foreground">
                <Loader2 className="size-3 animate-spin" aria-hidden />
                <span className="hidden @lg:inline">{t("Saving…")}</span>
              </span>
            ) : null}
            <span className="hidden px-1.5 text-xs text-muted-foreground tabular-nums @xl:inline">
              {width}×{height}
            </span>
            {editor.onUseImageSize ? (
              <IconButton label={t("Use the image size ({{width}}×{{height}})", { width, height })} onClick={() => editor.onUseImageSize?.({ width, height })}>
                <Proportions />
              </IconButton>
            ) : null}
            <LayersPopover layer={kind && layerLabel ? { kind, label: layerLabel } : null} inpaint={Boolean(inpaint)} onlyMasked={Boolean(inpaint?.onlyMasked)} />
            {/* by the device, not the width: a narrow editor with a keyboard has keys to list */}
            {keyboardHints ? <ShortcutsPopover open={helpOpen} onOpenChange={onHelpOpenChange} /> : null}
            {editor.noUpload ? null : (
              <>
                <Divider />
                <ReplaceButton onFiles={onFiles} />
                <IconButton label={t("Remove image")} onClick={onRemove}>
                  <X />
                </IconButton>
              </>
            )}
            <Divider />
            <IconButton label={maximized ? t("Exit full screen") : t("Edit in full screen")} keys={["F"]} onClick={() => onMaximize(!maximized)}>
              {maximized ? <Minimize2 /> : <Maximize2 />}
            </IconButton>
          </div>
        </div>
      </div>
    </div>
  )
}

function ReplaceButton({ onFiles }: { onFiles: (files: File[]) => void }) {
  const { t } = useTranslation()
  const input = useRef<HTMLInputElement>(null)
  return (
    <>
      <IconButton label={t("Replace image")} onClick={() => input.current?.click()}>
        <ImageUp />
      </IconButton>
      <input
        ref={input}
        type="file"
        accept="image/*"
        hidden
        onChange={(event) => {
          const files = Array.from(event.target.files ?? [])
          event.target.value = ""
          if (files.length > 0) onFiles(files)
        }}
      />
    </>
  )
}
