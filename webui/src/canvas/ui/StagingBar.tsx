/** Canvas staging film-strip bar and candidate split-compare overlay. */
import { type RefObject, useEffect, useRef } from "react"
import { useTranslation } from "react-i18next"
import { api } from "@/api/endpoints"
import { Check, ChevronLeft, ChevronRight, Columns2, Eye, Trash2, X } from "@/components/icons"
import { Button } from "@/components/ui/button"
import { Slider } from "@/components/ui/slider"
import { cn } from "@/lib/utils"
import { type StagedCandidate, type StagingSession, takeStagingFocus, useCanvasStaging } from "../state/staging"
import { Divider, IconButton, PANEL } from "./controls"

export function StagingOverlay({ stagingRef, docKey, staging, candidate }: { stagingRef: RefObject<HTMLDivElement | null>; docKey: string; staging: StagingSession; candidate: StagedCandidate }) {
  const { t } = useTranslation()
  return (
    <div ref={stagingRef} data-testid="canvas-staging-overlay" className="pointer-events-none absolute top-0 left-0 z-[2] origin-top-left overflow-hidden">
      <img
        src={api.fileUrl(candidate.fileId)}
        alt={candidate.label ?? ""}
        draggable={false}
        className="size-full object-contain"
        style={{
          opacity: staging.compareOriginal ? 0 : staging.opacity,
          clipPath: staging.splitCompare ? `inset(0 0 0 ${(staging.splitPosition * 100).toFixed(1)}%)` : undefined,
        }}
      />
      {staging.splitCompare && !staging.compareOriginal ? (
        <div
          role="slider"
          tabIndex={0}
          aria-label={t("Split compare")}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(staging.splitPosition * 100)}
          onPointerDown={(event) => {
            event.stopPropagation()
            const box = stagingRef.current?.getBoundingClientRect()
            if (!box || box.width === 0) return
            event.currentTarget.setPointerCapture?.(event.pointerId)
            const update = (x: number) => useCanvasStaging.getState().setSplitPosition(docKey, (x - box.left) / box.width)
            update(event.clientX)
            const onMove = (e: PointerEvent) => update(e.clientX)
            const onUp = () => {
              window.removeEventListener("pointermove", onMove)
              window.removeEventListener("pointerup", onUp)
              window.removeEventListener("pointercancel", onUp)
            }
            window.addEventListener("pointermove", onMove)
            window.addEventListener("pointerup", onUp)
            window.addEventListener("pointercancel", onUp)
          }}
          onKeyDown={(e) => {
            if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return
            e.preventDefault()
            e.stopPropagation()
            useCanvasStaging.getState().setSplitPosition(docKey, staging.splitPosition + (e.shiftKey ? 0.1 : 0.02) * (e.key === "ArrowRight" ? 1 : -1))
          }}
          className="pointer-events-auto absolute inset-y-0 w-3 -translate-x-1/2 cursor-ew-resize outline-none focus-visible:ring-3 focus-visible:ring-focus-ring"
          style={{ left: `${(staging.splitPosition * 100).toFixed(1)}%` }}
        >
          <span aria-hidden className="mx-auto block h-full w-0.5 bg-white shadow-[0_0_0_1px_rgb(0_0_0/0.35)]" />
        </div>
      ) : null}
    </div>
  )
}

type StagingBarProps = {
  session: StagingSession
  docKey: string
  busy?: boolean
  onPrev?: () => void
  onNext?: () => void
  onSelect?: (index: number) => void
  onOpacityChange?: (opacity: number) => void
  onCompareOriginalChange?: (compare: boolean) => void
  onToggleSplit?: () => void
  onAccept: (candidate: StagedCandidate) => void
  onDiscardCurrent?: () => void
  onDiscardAll?: () => void
}

export function StagingBar({
  session,
  docKey,
  busy = false,
  onPrev,
  onNext,
  onSelect,
  onOpacityChange,
  onCompareOriginalChange,
  onToggleSplit,
  onAccept,
  onDiscardCurrent,
  onDiscardAll,
}: StagingBarProps) {
  const { t } = useTranslation()
  const bar = useRef<HTMLDivElement>(null)
  const count = session.candidates.length
  const active = session.candidates[session.index]
  useEffect(() => {
    if (takeStagingFocus(docKey)) bar.current?.focus()
  }, [docKey])
  if (!active) return null
  const store = () => useCanvasStaging.getState()

  return (
    <div
      ref={bar}
      role="toolbar"
      aria-label={t("Canvas staging")}
      tabIndex={-1}
      data-toast-obstacle
      className={cn(PANEL, "flex max-w-[calc(100%-0.5rem)] items-center gap-1 px-2 py-1 outline-none focus-visible:ring-3 focus-visible:ring-focus-ring")}
    >
      <IconButton label={t("Previous candidate")} keys={["←"]} onClick={onPrev ?? (() => store().prev(docKey))} disabled={count <= 1 || busy}><ChevronLeft /></IconButton>
      <div className="flex items-center gap-2 px-1">
        <span className="font-mono text-xs font-medium text-foreground tabular-nums" aria-live="polite">
          <span aria-hidden>{session.index + 1} / {count}</span>
          <span className="sr-only">{t("Candidate {{index}} of {{count}}", { index: session.index + 1, count })}</span>
        </span>
        {count > 1 ? (
          <div className="hidden items-center @[43rem]/staging:flex">
            {session.candidates.map((c, idx) => (
              <button
                key={`${c.fileId}-${idx}`}
                type="button"
                aria-label={t("Candidate {{index}} of {{count}}", { index: idx + 1, count })}
                aria-pressed={idx === session.index}
                onClick={() => (onSelect ? onSelect(idx) : store().select(docKey, idx))}
                className="group grid size-6 place-items-center rounded-sm outline-none focus-visible:ring-3 focus-visible:ring-focus-ring"
              >
                <span aria-hidden className={cn("block h-1.5 rounded-full transition-colors duration-150", idx === session.index ? "w-4 bg-foreground" : "w-1.5 bg-muted-foreground group-hover:bg-foreground")} />
              </button>
            ))}
          </div>
        ) : null}
      </div>
      <IconButton label={t("Next candidate")} keys={["→"]} onClick={onNext ?? (() => store().next(docKey))} disabled={count <= 1 || busy}><ChevronRight /></IconButton>
      <Divider />
      <div className="hidden items-center gap-1.5 px-1 @[36.5rem]/staging:flex">
        <Slider
          value={[Math.round(session.opacity * 100)]}
          min={0}
          max={100}
          step={1}
          getAriaLabel={() => t("Overlay opacity")}
          onValueChange={(v) => {
            const next = Array.isArray(v) ? v[0] : v
            if (typeof next === "number") (onOpacityChange ?? ((o) => store().setOpacity(docKey, o)))(next / 100)
          }}
          className="w-18"
        />
        <span className="w-8 text-right font-mono text-[0.6875rem] text-muted-foreground tabular-nums">{Math.round(session.opacity * 100)}%</span>
      </div>
      <IconButton label={t("Show the original")} pressed={session.compareOriginal} onClick={() => (onCompareOriginalChange ?? ((v) => store().setCompareOriginal(docKey, v)))(!session.compareOriginal)} disabled={busy}>
        <Eye />
      </IconButton>
      <IconButton label={t("Split compare")} pressed={session.splitCompare} onClick={onToggleSplit ?? (() => store().toggleSplitCompare(docKey))} disabled={busy}>
        <Columns2 />
      </IconButton>
      <Divider />
      <Button size="sm" variant="secondary" className="h-7 gap-1 px-2 text-xs font-medium @[29rem]/staging:px-2.5" aria-label={t("Accept as base layer")} title={t("Accept as base layer")} disabled={busy} onClick={() => onAccept(active)}>
        <Check className="size-3.5" aria-hidden />
        <span className="hidden @[29rem]/staging:inline">{t("Accept as base layer")}</span>
      </Button>
      <IconButton label={t("Discard candidate")} keys={["Esc"]} onClick={onDiscardCurrent ?? (() => store().discardCurrent(docKey))} disabled={busy}><X /></IconButton>
      {count > 1 ? <IconButton label={t("Discard all")} onClick={onDiscardAll ?? (() => store().discardAll(docKey))} disabled={busy}><Trash2 /></IconButton> : null}
    </div>
  )
}
