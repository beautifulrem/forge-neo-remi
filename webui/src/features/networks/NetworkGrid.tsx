/** Virtualized network card grid / list with keyboard listbox navigation. */
import { useVirtualizer } from "@tanstack/react-virtual"
import { type Ref, useEffect, useId, useImperativeHandle, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import type { NetworkItem, NetworkKind } from "@/api/types"
import { Skeleton } from "@/components/ui/skeleton"
import { useElementSize } from "@/lib/use-element-width"
import { cn } from "@/lib/utils"
import { GAP, gridLayout, isEditable, type MenuAnchor, moveIndex } from "./actions"
import { type ItemAction, NetworkCard, NetworkRow } from "./NetworkCard"
import { type IndexRange, itemKey } from "./queries"
import type { CardSize, ViewMode } from "./store"

export type GridHandle = { focus: () => void }

type GridProps = {
  items: readonly (NetworkItem | undefined)[]
  total: number
  kind: NetworkKind | undefined
  view: ViewMode
  size: CardSize
  isActive: (item: NetworkItem) => boolean
  currentArch: string | null | undefined
  onRangeChange: (range: IndexRange) => void
  onApply: (item: NetworkItem) => void
  onAction: (action: ItemAction, item: NetworkItem, anchor: MenuAnchor) => void
  label: string
  className?: string
  ref?: Ref<GridHandle>
}

const mismatchOf = (item: NetworkItem, kind: NetworkKind | undefined, current: string | null | undefined) =>
  Boolean(item.arch && current && item.arch !== current && (kind?.action === "prompt" || kind?.action === "checkpoint"))

export function NetworkGrid({ items, total, kind, view, size, isActive, currentArch, onRangeChange, onApply, onAction, label, className, ref }: GridProps) {
  "use no memo"
  const { t } = useTranslation()
  const id = useId()
  const [scroller, setScroller] = useState<HTMLDivElement | null>(null)
  const { width, height } = useElementSize(scroller)
  const layout = gridLayout(Math.max(0, width - 16), height, view, size)
  const count = Math.max(total, items.length)
  const [cursorState, setCursor] = useState(-1)
  const cursor = Math.min(cursorState, count - 1)
  const cursorRef = useRef(cursor)
  cursorRef.current = cursor

  useImperativeHandle(ref, () => ({ focus: () => scroller?.focus() }), [scroller])

  // oxlint-disable-next-line react/incompatible-library -- opted out of memoisation above
  const virtualizer = useVirtualizer({
    count: Math.ceil(count / layout.columns),
    getScrollElement: () => scroller,
    estimateSize: () => layout.rowHeight,
    overscan: layout.overscan,
    paddingStart: 8,
    paddingEnd: 8,
  })
  const pitch = useRef(layout.rowHeight)
  useEffect(() => {
    if (pitch.current !== layout.rowHeight) {
      pitch.current = layout.rowHeight
      virtualizer.measure()
    }
  }, [layout.rowHeight, virtualizer])

  const virtualRows = virtualizer.getVirtualItems()
  const firstIndex = (virtualRows[0]?.index ?? 0) * layout.columns
  const lastIndex = Math.min(count, ((virtualRows.at(-1)?.index ?? -1) + 1) * layout.columns) - 1
  const reportRange = useRef(onRangeChange)
  reportRange.current = onRangeChange
  useEffect(() => { reportRange.current({ start: firstIndex, end: lastIndex }) }, [firstIndex, lastIndex])
  let waiting = false
  for (let i = firstIndex; i <= lastIndex && !waiting; i++) waiting = !items[i]

  const optionId = (index: number) => `${id}-o${index}`
  const cursorItem = cursor >= 0 ? items[cursor] : undefined
  const activeDescendant = cursorItem && virtualRows.some((row) => row.index === Math.floor(cursor / layout.columns)) ? optionId(cursor) : undefined

  const onKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    if (event.target !== event.currentTarget || event.ctrlKey || event.metaKey || event.altKey) return
    const next = moveIndex(event.key, cursorRef.current, count, layout.columns, Math.max(1, Math.floor(height / layout.rowHeight) - 1))
    if (next !== null) {
      event.preventDefault()
      setCursor(next)
      virtualizer.scrollToIndex(Math.floor(next / layout.columns), { align: "auto" })
      return
    }
    if (!cursorItem) return
    const anchor = scroller?.querySelector<HTMLElement>(`[data-index="${cursor}"]`) ?? scroller
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault()
      onApply(cursorItem)
    } else if ((event.key === "F10" && event.shiftKey) || event.key === "ContextMenu" || event.key === ".") {
      event.preventDefault()
      if (anchor) onAction("menu", cursorItem, anchor)
    } else if (event.key.toLowerCase() === "i" && !event.shiftKey) {
      event.preventDefault()
      if (anchor) onAction("metadata", cursorItem, anchor)
    } else if (event.key.toLowerCase() === "e" && !event.shiftKey && (kind?.fields.length ?? 0) > 0 && isEditable(cursorItem)) {
      event.preventDefault()
      if (anchor) onAction("edit", cursorItem, anchor)
    }
  }

  const handlers = useRef({ onApply, onAction })
  handlers.current = { onApply, onAction }
  const [{ apply, action }] = useState(() => ({
    apply: (item: NetworkItem, index: number) => { setCursor(index); handlers.current.onApply(item) },
    action: (name: ItemAction, item: NetworkItem, index: number, anchor: MenuAnchor) => { setCursor(index); handlers.current.onAction(name, item, anchor) },
  }))

  const Item = view === "list" ? NetworkRow : NetworkCard
  return (
    <>
      <div
        ref={setScroller}
        role="listbox"
        aria-label={label}
        aria-multiselectable="true"
        aria-activedescendant={activeDescendant}
        aria-busy={waiting || undefined}
        aria-keyshortcuts="Enter I E Shift+F10"
        aria-orientation={view === "list" ? "vertical" : undefined}
        tabIndex={0}
        onKeyDown={onKeyDown}
        onFocus={(e) => { if (e.target === e.currentTarget && cursorRef.current < 0 && items.length > 0) setCursor(0) }}
        className={cn("group/grid @container relative min-h-0 overflow-y-auto overscroll-contain px-2 outline-none focus-visible:ring-3 focus-visible:ring-focus-ring focus-visible:ring-inset", className)}
      >
        <div className="relative w-full" style={{ height: virtualizer.getTotalSize() }}>
          {virtualRows.map((row) => {
            const start = row.index * layout.columns
            return (
              <div key={row.key} role="none" className="absolute top-0 left-0 flex w-full" style={{ transform: `translateY(${row.start}px)`, gap: GAP, height: layout.cellHeight }}>
                {Array.from({ length: Math.min(layout.columns, count - start) }, (_, col) => {
                  const index = start + col
                  const item = items[index]
                  return (
                    <div key={item ? itemKey(item) : `pending-${index}`} role="none" style={{ width: layout.cellWidth, height: layout.cellHeight }} className="shrink-0">
                      {item ? (
                        <Item item={item} kind={kind} id={optionId(index)} index={index} active={isActive(item)} cursor={index === cursor} mismatch={mismatchOf(item, kind, currentArch)} width={layout.cellWidth} onApply={apply} onAction={action} />
                      ) : (
                        <Skeleton aria-hidden className={view === "list" ? "size-full rounded-lg" : "size-full rounded-md"} />
                      )}
                    </div>
                  )
                })}
              </div>
            )
          })}
        </div>
      </div>
      {count === 0 ? null : <p className="sr-only" aria-live="polite">{t("Items: {{count}}", { count })}</p>}
    </>
  )
}
