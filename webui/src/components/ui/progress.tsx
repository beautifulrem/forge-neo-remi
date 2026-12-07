"use client"

import type { ComponentProps } from "react"
import { cn } from "cn"

type ProgressProps = ComponentProps<"div"> & {
  value?: number | null
  min?: number
  max?: number
}

function Progress({ className, children, value, min = 0, max = 100, ...props }: ProgressProps) {
  const numeric = typeof value === "number" && Number.isFinite(value) ? value : null
  const percent = numeric === null || max <= min ? 0 : Math.min(100, Math.max(0, ((numeric - min) / (max - min)) * 100))
  return (
    <div
      role="progressbar"
      aria-valuemin={min}
      aria-valuemax={max}
      aria-valuenow={numeric ?? undefined}
      data-slot="progress"
      className={cn("flex flex-wrap gap-3", className)}
      {...props}
    >
      {children}
      <div className="relative flex h-1 w-full items-center overflow-x-hidden rounded-full bg-muted" data-slot="progress-track">
        <div
          data-slot="progress-indicator"
          // No transition: progress moves once per sampling step, and an animated width would lay out and
          // repaint ~10 frames per step while the GPU samples.
          className="h-full bg-primary"
          style={{ width: `${percent}%` }}
        />
      </div>
    </div>
  )
}

export { Progress }
