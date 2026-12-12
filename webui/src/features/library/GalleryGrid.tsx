/** Virtualized justified-row / masonry-column gallery grid with roving focus and prefetching. */
import { defaultRangeExtractor, useVirtualizer } from "@tanstack/react-virtual"
import type { TFunction } from "i18next"
import { type MouseEvent, memo, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { api } from "@/api/endpoints"
import type { GalleryItem } from "@/api/types"
import { Check, Star } from "@/components/icons"
import { LoadMoreStatus } from "@/components/LoadMoreStatus"
import { splitInfotext } from "@/features/infotext/display"
import { useElementWidth } from "@/lib/use-element-width"
import { useRemeasure } from "@/lib/use-virtual"
import { cn } from "@/lib/utils"
import type { GalleryLayout } from "./filters"
import { aspectOf, justifiedNeighbor, justifiedRows, masonryColumns, rowOf, thumbWidth, TILE_SIZES, type TileSize } from "./layout"

const GAP = 6
const PADDING = 12
const PREFETCH_VIEWPORTS = 4

type GalleryGridProps = {
  items: readonly GalleryItem[]
  layout: GalleryLayout
  size: TileSize
  selected: ReadonlySet<string>
  onActivate: (item: GalleryItem, event: { shiftKey: boolean; ctrlKey: boolean; metaKey: boolean }) => void
  onToggleSelect: (item: GalleryItem, event: { shiftKey: boolean }) => void
  onStar: (item: GalleryItem) => void
  hasMore: boolean
  loadingMore: boolean
  loadFailed?: boolean
  onLoadMore: () => void
  total?: number
}

function usePinnedRoom(element: HTMLElement | null): number {
  const [room, setRoom] = useState(0)
  useEffect(() => {
    if (!element) return
    const update = () => setRoom(parseFloat(element.style.scrollPaddingBottom) || 0)
    update()
    const observer = new MutationObserver(update)
    observer.observe(element, { attributes: true, attributeFilter: ["style"] })
    return () => observer.disconnect()
  }, [element])
  return room
}

const labels = new WeakMap<GalleryItem, string>()
function label(item: GalleryItem): string {
  let text = labels.get(item)
  if (text === undefined) {
    const prompt = item.infotext ? splitInfotext(item.infotext).prompt : ""
    text = prompt ? prompt.slice(0, 140) : item.name
    labels.set(item, text)
  }
  return text
}

type TileProps = {
  item: GalleryItem
  width: number
  height: number
  selected: boolean
  selecting: boolean
  index: number
  total: number
  current: boolean
  onFocusTile: (index: number) => void
  register: (id: string, element: HTMLButtonElement | null) => void
  t: TFunction
} & Pick<GalleryGridProps, "onActivate" | "onToggleSelect" | "onStar">

const keepFocus = (e: MouseEvent) => e.preventDefault()

const Tile = memo(function Tile({ item, width, height, selected, selecting, index, total, current, onFocusTile, register, t, onActivate, onToggleSelect, onStar }: TileProps) {
  return (
    <div
      role="listitem"
      data-gallery-tile
      aria-posinset={index + 1}
      aria-setsize={total}
      className={cn("group/tile relative overflow-hidden rounded-md bg-muted outline-none [contain:strict]", selected && "ring-3 ring-primary ring-offset-2 ring-offset-background")}
      style={{ width, height }}
    >
      <button
        ref={(el) => register(item.id, el)}
        type="button"
        tabIndex={current ? 0 : -1}
        aria-label={label(item)}
        aria-pressed={selecting ? selected : undefined}
        aria-describedby="gallery-grid-keys"
        aria-keyshortcuts="Space F"
        onFocus={() => onFocusTile(index)}
        onClick={(e) => onActivate(item, e)}
        onKeyDown={(e) => {
          if (e.key === " " && !e.repeat) {
            e.preventDefault()
            onToggleSelect(item, e)
          } else if ((e.key === "f" || e.key === "F") && !e.ctrlKey && !e.metaKey && !e.altKey && !e.repeat) {
            e.preventDefault()
            onStar(item)
          }
        }}
        className="relative block size-full cursor-zoom-in outline-none after:pointer-events-none after:absolute after:inset-0 focus-visible:after:outline-3 focus-visible:after:-outline-offset-3 focus-visible:after:outline-solid focus-visible:after:outline-focus-ring data-[selecting]:cursor-pointer"
        data-selecting={selecting || undefined}
      >
        <img
          src={api.thumbUrl(item.id, thumbWidth(width))}
          alt=""
          loading="lazy"
          decoding="async"
          draggable={false}
          className={cn("size-full object-cover transition-transform duration-200", selected ? "scale-[0.94] rounded-sm" : "group-hover/tile:scale-[1.02]")}
        />
      </button>
      <div
        className="group/overlay pointer-events-none absolute inset-x-0 top-0 flex items-start justify-between gap-1 bg-gradient-to-b from-black/45 to-transparent p-1.5 opacity-0 transition-opacity group-has-[:focus-visible]/tile:opacity-100 group-hover/tile:opacity-100 data-[shown]:opacity-100"
        data-shown={selecting || selected || undefined}
      >
        <button
          type="button"
          role="checkbox"
          tabIndex={-1}
          aria-checked={selected}
          aria-label={t("Select {{name}}", { name: item.name })}
          onMouseDown={keepFocus}
          onClick={(e) => onToggleSelect(item, e)}
          className={cn(
            "pointer-events-none group-hover/tile:pointer-events-auto group-has-[:focus-visible]/tile:pointer-events-auto group-data-[shown]/overlay:pointer-events-auto relative m-0.5 grid size-5 place-items-center rounded-full border-2 border-white/90 after:absolute after:-inset-1.5 after:rounded-full text-primary-foreground outline-none focus-visible:ring-3 focus-visible:ring-focus-ring",
            selected ? "border-primary bg-primary" : "bg-black/20 hover:bg-black/40",
          )}
        >
          {selected ? <Check className="size-3" strokeWidth={3} aria-hidden /> : null}
        </button>
        <button
          type="button"
          tabIndex={-1}
          aria-pressed={item.starred}
          aria-label={t("Star")}
          onMouseDown={keepFocus}
          onClick={() => onStar(item)}
          className="pointer-events-none group-hover/tile:pointer-events-auto group-has-[:focus-visible]/tile:pointer-events-auto group-data-[shown]/overlay:pointer-events-auto grid size-6 place-items-center rounded-full text-white outline-none hover:bg-black/30 focus-visible:ring-3 focus-visible:ring-focus-ring"
        >
          <Star className={cn("size-4 drop-shadow", item.starred && "fill-star text-star")} aria-hidden />
        </button>
      </div>
      {item.starred && !selecting ? (
        <Star className="pointer-events-none absolute top-2 right-2 size-4 fill-star text-star drop-shadow group-hover/tile:opacity-0 group-has-[:focus-visible]/tile:opacity-0" aria-hidden />
      ) : null}
    </div>
  )
})

export function GalleryGrid(props: GalleryGridProps) {
  "use no memo"
  const { t } = useTranslation()
  const { items, layout, size, selected, hasMore, loadingMore, loadFailed = false, onLoadMore } = props
  const [scroller, setScroller] = useState<HTMLDivElement | null>(null)
  const width = useElementWidth(scroller, PADDING * 2)
  const barRoom = usePinnedRoom(scroller)
  const target = TILE_SIZES[size]
  const aspects = useMemo(() => items.map((i) => aspectOf(i.width, i.height)), [items])
  const rows = useMemo(() => (layout === "justified" ? justifiedRows(aspects, width, target, GAP) : []), [layout, aspects, width, target])
  const columns = useMemo(() => masonryColumns(width, target, GAP), [width, target])
  const selecting = selected.size > 0
  const total = props.total ?? items.length

  const [active, setActive] = useState(0)
  const current = Math.max(0, Math.min(active, items.length - 1))
  const [focusInside, setFocusInside] = useState(false)
  const pinned = focusInside && items.length > 0 ? (layout === "justified" ? rowOf(rows, current) : current) : -1

  const getScrollElement = useCallback(() => scroller, [scroller])
  const estimateSize = useCallback(
    (i: number) => (layout === "justified" ? (rows[i]?.height ?? target) : columns.width / (aspects[i] ?? 1)) + GAP,
    [layout, rows, target, columns, aspects],
  )
  const getItemKey = useCallback((i: number) => (layout === "justified" ? `row-${rows[i]?.start ?? i}` : (items[i]?.id ?? i)), [layout, rows, items])
  const rangeExtractor = useCallback(
    (range: Parameters<typeof defaultRangeExtractor>[0]) => {
      const indexes = defaultRangeExtractor(range)
      return pinned >= 0 && !indexes.includes(pinned) ? [...indexes, pinned].sort((a, b) => a - b) : indexes
    },
    [pinned],
  )
  // oxlint-disable-next-line react/incompatible-library -- opted out of memoisation above
  const virtualizer = useVirtualizer({
    count: layout === "justified" ? rows.length : items.length,
    getScrollElement,
    estimateSize,
    lanes: layout === "masonry" ? columns.count : 1,
    overscan: layout === "justified" ? 4 : 12,
    paddingStart: PADDING,
    paddingEnd: PADDING,
    scrollPaddingEnd: barRoom,
    getItemKey,
    rangeExtractor,
  })
  useRemeasure(virtualizer, `${layout}:${size}:${Math.round(width)}:${columns.count}`)

  const virtualItems = virtualizer.getVirtualItems()
  const viewport = scroller?.clientHeight ?? 0
  const nearEnd = items.length > 0 && virtualizer.getTotalSize() - (virtualizer.scrollOffset ?? 0) - viewport < Math.max(viewport, 1) * PREFETCH_VIEWPORTS
  useEffect(() => {
    if (hasMore && !loadingMore && !loadFailed && nearEnd) onLoadMore()
  }, [nearEnd, items.length, hasMore, loadingMore, loadFailed, onLoadMore])

  const tileIndexes = (v: { index: number }) => {
    if (layout !== "justified") return [v.index]
    const row = rows[v.index]
    return row ? Array.from({ length: row.end - row.start }, (_, o) => row.start + o) : []
  }
  const scrollTop = virtualizer.scrollOffset ?? 0
  const inView = virtualItems.filter((v) => v.end > scrollTop)

  // Scroll anchor: prepended items (new outputs) must not shift what is on
  // screen. Each render records the topmost visible item; when `items` changes
  // we restore it at the same viewport offset from its new measured position.
  const anchorRef = useRef<{ id: string; start: number; scrollTop: number } | null>(null)
  const prevItemsRef = useRef(items)
  useLayoutEffect(() => {
    const anchor = anchorRef.current
    if (prevItemsRef.current !== items) {
      prevItemsRef.current = items
      if (anchor && scroller && scroller.scrollTop > 1) {
        const index = items.findIndex((item) => item.id === anchor.id)
        if (index >= 0) {
          const lane = layout === "justified" ? rowOf(rows, index) : index
          const measured = virtualizer.measurementsCache.find((m) => m.index === lane)
          if (measured) scroller.scrollTop = measured.start - (anchor.start - anchor.scrollTop)
        }
      }
    }
    anchorRef.current = null
    const top = inView[0]
    if (top) {
      const first = items[tileIndexes(top)[0] ?? -1]
      if (first) anchorRef.current = { id: first.id, start: top.start, scrollTop }
    }
  })
  const rendered = virtualItems.some((v) => tileIndexes(v).includes(current))
  const tabStop = rendered ? current : (tileIndexes(inView[0] ?? virtualItems[0] ?? { index: -1 })[0] ?? current)
  const buttons = useRef(new Map<string, HTMLButtonElement>())
  const pendingFocus = useRef<string | null>(null)
  const register = useCallback((id: string, el: HTMLButtonElement | null) => {
    if (el) {
      buttons.current.set(id, el)
      if (pendingFocus.current === id) {
        pendingFocus.current = null
        el.focus({ preventScroll: true })
      }
    } else buttons.current.delete(id)
  }, [])

  const room = useRef(barRoom)
  useEffect(() => {
    const grew = barRoom > room.current
    room.current = barRoom
    const item = items[current]
    const el = item ? buttons.current.get(item.id) : undefined
    if (!grew || !scroller || !el || document.activeElement !== el) return
    const tile = el.getBoundingClientRect()
    const view = scroller.getBoundingClientRect()
    if (tile.top < view.bottom && tile.bottom > view.bottom - barRoom) virtualizer.scrollToIndex(layout === "justified" ? Math.max(0, rowOf(rows, current)) : current, { align: "auto" })
  }, [barRoom, scroller, items, layout, rows, current, virtualizer])

  const focusIndex = (index: number) => {
    const idx = Math.max(0, Math.min(index, items.length - 1))
    const item = items[idx]
    if (!item) return
    setActive(idx)
    virtualizer.scrollToIndex(layout === "justified" ? Math.max(0, rowOf(rows, idx)) : idx, { align: "auto" })
    const el = buttons.current.get(item.id)
    if (el) el.focus({ preventScroll: true })
    else pendingFocus.current = item.id
  }
  const sameLane = (index: number, dir: -1 | 1): number | null => {
    const lane = virtualizer.measurementsCache[index]?.lane
    if (lane === undefined) return null
    for (let o = index + dir; o >= 0 && o < items.length; o += dir) if (virtualizer.measurementsCache[o]?.lane === lane) return o
    return null
  }
  const onGridKey = (e: React.KeyboardEvent) => {
    if (e.altKey || e.ctrlKey || e.metaKey || !(e.target instanceof HTMLElement) || !e.target.closest("[data-gallery-tile]")) return
    let next: number | null = null
    if (e.key === "ArrowLeft") next = current - 1
    else if (e.key === "ArrowRight") next = current + 1
    else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      const dir = e.key === "ArrowUp" ? -1 : 1
      next = layout === "justified" ? justifiedNeighbor(rows, current, dir, GAP) : sameLane(current, dir)
    } else if (e.key === "Home") next = 0
    else if (e.key === "End") next = items.length - 1
    else return
    e.preventDefault()
    if (next !== null && next >= 0 && next < items.length && next !== current) focusIndex(next)
  }

  const tileProps = { onActivate: props.onActivate, onToggleSelect: props.onToggleSelect, onStar: props.onStar, selecting, total, onFocusTile: setActive, register, t }

  return (
    <div ref={setScroller} className="h-full overflow-y-auto overscroll-contain" data-gallery-scroller data-testid="gallery-scroller">
      <p id="gallery-grid-keys" className="sr-only">{t("Arrow keys move between images, Enter opens one, Space selects it, Shift+Space extends the selection, F stars it.")}</p>
      <div
        role="list"
        aria-label={t("Images")}
        aria-busy={loadingMore || undefined}
        className="relative"
        style={{ height: virtualizer.getTotalSize(), marginInline: PADDING }}
        onKeyDown={onGridKey}
        onFocus={() => setFocusInside(true)}
        onBlur={(e) => !e.currentTarget.contains(e.relatedTarget as Node | null) && setFocusInside(false)}
      >
        {virtualItems.map((v) => {
          if (layout === "justified") {
            const row = rows[v.index]
            if (!row) return null
            return (
              <div key={v.key} role="none" className="absolute inset-x-0 top-0 flex" style={{ transform: `translateY(${v.start}px)`, gap: GAP }}>
                {items.slice(row.start, row.end).map((item, o) => (
                  <Tile key={item.id} item={item} index={row.start + o} width={row.widths[o] ?? target} height={row.height} selected={selected.has(item.id)} current={row.start + o === tabStop} {...tileProps} />
                ))}
              </div>
            )
          }
          const item = items[v.index]
          if (!item) return null
          return (
            <div key={v.key} role="none" className="absolute top-0" style={{ transform: `translate(${v.lane * (columns.width + GAP)}px, ${v.start}px)`, width: columns.width }}>
              <Tile item={item} index={v.index} width={columns.width} height={columns.width / (aspects[v.index] ?? 1)} selected={selected.has(item.id)} current={v.index === tabStop} {...tileProps} />
            </div>
          )
        })}
      </div>
      <LoadMoreStatus loading={loadingMore} failed={loadFailed} onRetry={onLoadMore} />
      {barRoom > 0 ? <div aria-hidden style={{ height: barRoom }} /> : null}
    </div>
  )
}
