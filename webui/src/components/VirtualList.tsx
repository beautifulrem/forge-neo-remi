/** Lazy-only virtualized vertical list supporting ancestor scroll roots and optional infinite loading. */
import { useVirtualizer } from "@tanstack/react-virtual"
import { type ReactNode, useRef, useState } from "react"
import { LoadMoreStatus } from "@/components/LoadMoreStatus"
import { useNearEnd, useScrollMargin } from "@/lib/use-virtual"
import { cn } from "@/lib/utils"

export function VirtualList<T>({
  items,
  estimateSize,
  overscan = 6,
  getKey,
  renderItem,
  ariaLabel,
  scroll = "self",
  total,
  hasMore = false,
  loadingMore = false,
  loadFailed = false,
  onLoadMore,
  className,
  rowClassName,
}: {
  items: readonly T[]
  estimateSize: number | ((index: number) => number)
  overscan?: number
  getKey: (item: T, index: number) => string | number
  renderItem: (item: T, index: number) => ReactNode
  ariaLabel: string
  scroll?: "self" | "ancestor"
  total?: number | null
  hasMore?: boolean
  loadingMore?: boolean
  loadFailed?: boolean
  onLoadMore?: () => void
  className?: string
  rowClassName?: string
}) {
  "use no memo"
  const [selfScroller, setSelfScroller] = useState<HTMLDivElement | null>(null)
  const listRef = useRef<HTMLDivElement>(null)
  const ancestor = useScrollMargin(listRef, scroll === "ancestor" ? !items.length : false)
  const margin = scroll === "ancestor" ? ancestor.margin : 0
  const getScrollElement = () => (scroll === "ancestor" ? ancestor.scrollRoot : selfScroller)

  // oxlint-disable-next-line react/incompatible-library -- opted out of memoisation above
  const virtualizer = useVirtualizer({
    count: items.length,
    getScrollElement,
    estimateSize: typeof estimateSize === "function" ? estimateSize : () => estimateSize,
    overscan,
    scrollMargin: margin,
    getItemKey: (i) => {
      const item = items[i]
      return item !== undefined ? getKey(item, i) : i
    },
  })

  const rows = virtualizer.getVirtualItems()
  useNearEnd(rows.at(-1)?.index ?? -1, items.length, { hasMore, loading: loadingMore, failed: loadFailed, onLoadMore })
  const setSize = total ?? (hasMore ? -1 : items.length)

  const body = (
    <div ref={listRef} role="list" aria-label={ariaLabel} className="relative" style={{ height: virtualizer.getTotalSize() }}>
      {rows.map((row) => {
        const item = items[row.index]
        if (item === undefined) return null
        return (
          <div
            key={row.key}
            ref={virtualizer.measureElement}
            data-index={row.index}
            role="listitem"
            aria-posinset={row.index + 1}
            aria-setsize={setSize}
            className={cn("absolute inset-x-0 top-0", rowClassName)}
            style={{ transform: `translateY(${row.start - margin}px)` }}
          >
            {renderItem(item, row.index)}
          </div>
        )
      })}
    </div>
  )

  if (scroll === "ancestor") return <div className={className}>{body}</div>
  return (
    <div ref={setSelfScroller} className={cn("min-h-0 flex-1 overflow-y-auto", className)}>
      {body}
      {onLoadMore ? <LoadMoreStatus loading={loadingMore} failed={loadFailed} onRetry={onLoadMore} /> : null}
    </div>
  )
}
