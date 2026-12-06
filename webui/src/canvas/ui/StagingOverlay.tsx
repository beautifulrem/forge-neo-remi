/** Staged generation candidate overlay with optional split-compare drag slider. */
import type { RefObject } from "react"
import { useTranslation } from "react-i18next"
import { api } from "@/api/endpoints"
import { type StagedCandidate, type StagingSession, useCanvasStaging } from "../state/staging"

type StagingOverlayProps = {
  stagingRef: RefObject<HTMLDivElement | null>
  docKey: string
  staging: StagingSession
  candidate: StagedCandidate
}

export function StagingOverlay({ stagingRef, docKey, staging, candidate }: StagingOverlayProps) {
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
            const target = event.currentTarget
            target.setPointerCapture?.(event.pointerId)
            const update = (clientX: number) => useCanvasStaging.getState().setSplitPosition(docKey, (clientX - box.left) / box.width)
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
          onKeyDown={(event) => {
            if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
              event.preventDefault()
              event.stopPropagation()
              const step = event.shiftKey ? 0.1 : 0.02
              useCanvasStaging.getState().setSplitPosition(docKey, staging.splitPosition + (event.key === "ArrowRight" ? step : -step))
            }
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
