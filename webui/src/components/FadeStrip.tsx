/**
 * A strip that scrolls when it does not fit its pane (filter chips, toolbars,
 * navigation rail): its edges fade where there is more to scroll to, and the
 * item marked `data-active` is kept in view when `active` changes.
 */
import { type ComponentProps, useRef } from "react"
import { useScrollFade } from "@/lib/use-scroll-fade"
import { cn } from "@/lib/utils"

export function FadeStrip({ active, axis = "x", className, style, ...props }: ComponentProps<"div"> & { active?: unknown; axis?: "x" | "y" }) {
  const strip = useRef<HTMLDivElement>(null)
  const fade = useScrollFade(strip, active, axis)
  // 4 px perpendicular padding (-my-1/py-1 on x): a scroller clips both axes, and controls' focus rings need room
  const base = axis === "x" ? "-my-1 overflow-x-auto py-1 [scrollbar-width:none]" : "overflow-y-auto [scrollbar-width:none]"
  return <div ref={strip} style={{ ...style, ...fade }} className={cn(base, className)} {...props} />
}
