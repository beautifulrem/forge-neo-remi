/** Gallery page: indexed outputs grid, filters, boards, bulk actions, viewer, and compare dialog. */
import { useInfiniteQuery } from "@tanstack/react-query"
import { useEffect, useEffectEvent, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { api } from "@/api/endpoints"
import { useLoadFailure } from "@/api/load-failure"
import { queryClient } from "@/api/queries"
import type { GalleryItem } from "@/api/types"
import { useRegisterCommands } from "@/app/commands"
import { HeaderSlot, ICON_SQUARE_BELOW_SM } from "@/app/header-slot"
import { Columns2, Download, GalleryVerticalEnd, Images, RefreshCw, Star, StarOff, Trash2, X } from "@/components/icons"
import { LazyBoundary } from "@/components/LazyBoundary"
import { RetryButton } from "@/components/LoadFailed"
import { PagePlaceholder } from "@/components/PagePlaceholder"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { errorText } from "@/features/errors/error-text"
import { AssignBoardPopover, BoardsBar } from "@/features/library/BoardsBar"
import type { CompareImage } from "@/features/library/CompareDialog"
import { DeleteDialog } from "@/features/library/DeleteDialog"
import { activeFilters, galleryQuery, useGalleryView } from "@/features/library/filters"
import { GalleryDetails } from "@/features/library/GalleryDetails"
import { GalleryGrid } from "@/features/library/GalleryGrid"
import { GalleryToolbar } from "@/features/library/GalleryToolbar"
import {
  asResult,
  downloadZip,
  EMPTY_SELECTION,
  galleryKeys,
  galleryListQuery,
  modeOf,
  openInPngInfo,
  ordered,
  prune,
  removeOutputs,
  select,
  selectAll,
  type Selection,
  starOutputs,
} from "@/features/library/queries"
import { sendToReferenceWithFeedback } from "@/features/send-to/result-actions"
import { LazyLightbox as Lightbox } from "@/features/lightbox/LazyLightbox"
import { retryableLazy } from "@/lib/retryable-lazy"
import { usePinnedBar } from "@/lib/use-pinned-bar"

const CompareDialog = retryableLazy(() => import("@/features/library/CompareDialog").then((m) => ({ default: m.CompareDialog })))
const gridScroller = (bar: HTMLElement): HTMLElement | null => bar.parentElement?.querySelector<HTMLElement>("[data-gallery-scroller]") ?? null

function BulkBar(props: {
  count: number
  selectedIds: readonly string[]
  activeBoardId: string | null
  onClear: () => void
  onZip: () => void
  onStar: (starred: boolean) => void
  onCompare: (() => void) | null
  onSendRef: () => void
  onDelete: () => void
}) {
  const { t } = useTranslation()
  const action = (label: string, onClick: () => void, icon: React.ReactNode, destructive = false) => (
    <Tooltip>
      <TooltipTrigger render={<Button variant={destructive ? "destructive" : "ghost"} size="icon-sm" aria-label={label} onClick={onClick} />}>{icon}</TooltipTrigger>
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  )
  return (
    <div role="toolbar" aria-label={t("Selected images")} data-toast-obstacle data-slot="floating-bar" className="pointer-events-auto flex items-center gap-1 rounded-md bg-popover p-1 pl-3 shadow-lg animate-in fade-in-0 slide-in-from-bottom-2">
      <span className="mr-1 text-sm font-medium tabular-nums">{t("{{count}} selected", { count: props.count })}</span>
      {action(t("Download as zip"), props.onZip, <Download />)}
      {action(t("Star"), () => props.onStar(true), <Star />)}
      {action(t("Unstar"), () => props.onStar(false), <StarOff />)}
      <AssignBoardPopover fileIds={props.selectedIds} activeBoardId={props.activeBoardId} />
      {action(t("Send to Reference Image"), props.onSendRef, <Images />)}
      {props.onCompare ? action(t("Compare"), props.onCompare, <Columns2 />) : null}
      {action(t("Remove…"), props.onDelete, <Trash2 />, true)}
      {action(t("Clear selection"), props.onClear, <X />)}
    </div>
  )
}

export default function GalleryPage() {
  const { t, i18n } = useTranslation()
  const view = useGalleryView()
  const bulkBarRef = usePinnedBar("bottom", gridScroller)
  const query = galleryQuery(view)
  const queryKeyStr = JSON.stringify(query)
  const list = useInfiniteQuery(galleryListQuery(query))
  const failure = useLoadFailure(list)
  const items = list.data?.pages.flatMap((p) => p.items) ?? []
  const order = items.map((i) => i.id)
  const total = list.data && !list.hasNextPage ? items.length : (list.data?.pages[0]?.total ?? null)
  const { fetchNextPage, isFetchingNextPage } = list
  const readingOn = items.length === 0 && list.hasNextPage && !list.isFetchNextPageError
  useEffect(() => {
    if (readingOn && !isFetchingNextPage) void fetchNextPage()
  }, [readingOn, isFetchingNextPage, fetchNextPage])

  const [stored, setSelection] = useState<Selection>(EMPTY_SELECTION)
  const selection = prune(stored, order)
  const [viewing, setViewing] = useState<string | null>(null)
  const [extraViewed, setExtraViewed] = useState<Record<string, GalleryItem>>({})
  const lineageRequest = useRef(0)
  const [deleting, setDeleting] = useState<readonly string[] | null>(null)
  const [removing, setRemoving] = useState(false)
  const [comparing, setComparing] = useState<readonly [CompareImage, CompareImage] | null>(null)
  const [refreshing, setRefreshing] = useState(false)

  const selectedIds = ordered(selection, order)
  const byId = new Map(items.map((i) => [i.id, i]))
  const viewedItem = (id: string) => byId.get(id) ?? extraViewed[id]
  const viewed = viewing ? viewedItem(viewing) : undefined
  const closeViewing = () => {
    lineageRequest.current++
    setViewing(null)
  }

  const rescan = async () => {
    setRefreshing(true)
    try {
      const { added } = await api.scanOutputs()
      toast.success(added > 0 ? t("Found {{count}} new images", { count: added }) : t("The gallery is up to date"))
      await queryClient.resetQueries({ queryKey: galleryKeys.all })
    } catch (error) {
      toast.error(t("Could not scan the output folders"), { description: errorText(error) })
    } finally {
      setRefreshing(false)
    }
  }

  useRegisterCommands("gallery", [
    { id: "gallery.rescan", label: "Scan output folders for new images", group: "Gallery", run: () => void rescan() },
    { id: "gallery.starred", label: "Show starred images only", group: "Gallery", run: () => view.set({ starred: true }) },
  ])

  const onKey = useEffectEvent((e: KeyboardEvent) => {
    if (e.defaultPrevented) return
    const target = e.target instanceof Element ? e.target : null
    if (target?.closest("input, textarea, [contenteditable], [role=dialog], [role=alertdialog], [role=menu], [role=listbox]")) return
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "a" && order.length > 0) {
      e.preventDefault()
      setSelection(selectAll(order))
    } else if (e.key === "Escape" && selection.ids.size > 0) {
      setSelection(EMPTY_SELECTION)
    } else if ((e.key === "Delete" || e.key === "Backspace") && selection.ids.size > 0) {
      setDeleting(ordered(selection, order))
    }
  })
  useEffect(() => {
    const listener = (e: KeyboardEvent) => onKey(e)
    window.addEventListener("keydown", listener)
    return () => window.removeEventListener("keydown", listener)
  }, [])

  const toSend = (item: GalleryItem) => ({ fileId: item.id, width: item.width, height: item.height })
  const selectedItems = selectedIds.map((id) => byId.get(id)).filter((i): i is GalleryItem => Boolean(i))
  const gridCtx = useRef({ selection, order, fetchNextPage: list.fetchNextPage })
  useEffect(() => {
    gridCtx.current = { selection, order, fetchNextPage: list.fetchNextPage }
  })
  const handleLoadMore = () => {
    void gridCtx.current.fetchNextPage()
  }
  const handleActivate = (item: GalleryItem, e: { shiftKey: boolean; ctrlKey: boolean; metaKey: boolean }) => {
    const { selection: cur, order: ids } = gridCtx.current
    if (cur.ids.size > 0 || e.ctrlKey || e.metaKey || e.shiftKey) setSelection(select(cur, ids, item.id, modeOf(e)))
    else setViewing(item.id)
  }
  const handleToggleSelect = (item: GalleryItem, e: { shiftKey: boolean }) => {
    const { selection: cur, order: ids } = gridCtx.current
    setSelection(select(cur, ids, item.id, modeOf({ ...e, ctrlKey: false, metaKey: false })))
  }
  const handleStar = (item: GalleryItem) => {
    void starOutputs([item.id], !item.starred)
  }

  let body: React.ReactNode
  if (failure) {
    body = (
      <PagePlaceholder icon={GalleryVerticalEnd} title="Gallery unavailable" description={errorText(failure.error, {}, i18n.language)}>
        <RetryButton retrying={failure.retrying} onRetry={() => void list.refetch()} />
      </PagePlaceholder>
    )
  } else if (list.isPending || readingOn) {
    body = (
      <div className="grid grid-cols-[repeat(auto-fill,minmax(10rem,1fr))] gap-1.5 p-3" aria-busy="true">
        {Array.from({ length: 18 }, (_, i) => <Skeleton key={i} className="aspect-square" />)}
      </div>
    )
  } else if (items.length === 0) {
    body =
      activeFilters(view) > 0 ? (
        <PagePlaceholder icon={GalleryVerticalEnd} title="No images match" description="Try other filters, or clear them.">
          <Button variant="outline" size="sm" onClick={view.reset}>{t("Clear filters")}</Button>
        </PagePlaceholder>
      ) : (
        <PagePlaceholder icon={GalleryVerticalEnd} title="No images yet" description="Images you generate appear here. Older images in the output folders are found by a scan.">
          <Button variant="outline" size="sm" onClick={() => void rescan()} disabled={refreshing}>{t("Scan output folders")}</Button>
        </PagePlaceholder>
      )
  } else {
    body = (
      <GalleryGrid
        key={queryKeyStr}
        items={items}
        layout={view.layout}
        size={view.size}
        total={total ?? undefined}
        selected={selection.ids}
        hasMore={list.hasNextPage}
        loadingMore={list.isFetchingNextPage}
        loadFailed={list.isFetchNextPageError}
        onLoadMore={handleLoadMore}
        onActivate={handleActivate}
        onToggleSelect={handleToggleSelect}
        onStar={handleStar}
      />
    )
  }

  return (
    <div className="relative flex h-full flex-col">
      <HeaderSlot>
        <Button variant="ghost" size="sm" onClick={() => void rescan()} disabled={refreshing} title={t("Scan output folders for new images")} className={ICON_SQUARE_BELOW_SM}>
          <RefreshCw className={refreshing ? "animate-spin" : undefined} aria-hidden />
          <span className="max-sm:sr-only">{t("Rescan")}</span>
        </Button>
      </HeaderSlot>
      <GalleryToolbar />
      <BoardsBar activeItems={items.map(toSend)} count={items.length} total={total} failed={failure !== null} />
      <div className="min-h-0 flex-1">{body}</div>
      {selection.ids.size > 0 ? (
        <div key={queryKeyStr} ref={bulkBarRef} className="pointer-events-none absolute inset-x-0 bottom-4 flex justify-center px-3 md:bottom-[max(1rem,calc(env(safe-area-inset-bottom)+0.5rem))]">
          <BulkBar
            count={selection.ids.size}
            selectedIds={selectedIds}
            activeBoardId={view.boardId}
            onClear={() => setSelection(EMPTY_SELECTION)}
            onZip={() => void downloadZip(selectedIds)}
            onStar={(starred) => void starOutputs(selectedIds, starred)}
            onCompare={selectedItems.length === 2 ? () => setComparing([selectedItems[0]!, selectedItems[1]!]) : null}
            onSendRef={() => sendToReferenceWithFeedback(selectedItems.map(toSend))}
            onDelete={() => setDeleting(selectedIds)}
          />
        </div>
      ) : null}

      {viewing !== null ? (
        <Lightbox
          open
          onOpenChange={(open) => !open && closeViewing()}
          items={[...items, ...Object.values(extraViewed).filter((ex) => !byId.has(ex.id))].map(asResult)}
          current={viewing}
          onNavigate={(key) => {
            setViewing(key)
            if (order.indexOf(key) >= order.length - 5 && list.hasNextPage && !list.isFetchingNextPage) void list.fetchNextPage()
          }}
          tab={viewed?.tab === "img2img" ? "img2img" : "txt2img"}
          aside={(result) => {
            const item = viewedItem(result.fileId)
            return item ? (
              <GalleryDetails
                item={item}
                onDelete={(target) => setDeleting([target.id])}
                onClose={closeViewing}
                onSelectImage={(fileId) => {
                  if (viewedItem(fileId)) return setViewing(fileId)
                  const req = ++lineageRequest.current
                  void api.gallery.get(fileId).then(
                    (fetched) => {
                      if (req !== lineageRequest.current) return
                      setExtraViewed((prev) => ({ ...prev, [fetched.id]: fetched }))
                      setViewing(fetched.id)
                    },
                    () => {
                      if (req !== lineageRequest.current) return
                      closeViewing()
                      openInPngInfo(fileId)
                    },
                  )
                }}
              />
            ) : null
          }}
        />
      ) : null}

      <DeleteDialog
        ids={deleting}
        pending={removing}
        onCancel={() => {
          if (!removing) setDeleting(null)
        }}
        onConfirm={(ids, deleteFiles) => {
          if (removing) return
          const snapshot = order
          setRemoving(true)
          void (async () => {
            try {
              const ok = await removeOutputs(ids, deleteFiles)
              if (!ok) return
              setExtraViewed((prev) => {
                if (!ids.some((id) => id in prev)) return prev
                const next = { ...prev }
                for (const id of ids) delete next[id]
                return next
              })
              setViewing((cur) => {
                if (!cur || !ids.includes(cur)) return cur
                const idx = snapshot.indexOf(cur)
                return snapshot.find((id, i) => i > idx && !ids.includes(id)) ?? snapshot.find((id) => !ids.includes(id)) ?? null
              })
            } finally {
              setRemoving(false)
              setDeleting(null)
            }
          })()
        }}
      />
      {comparing !== null ? (
        <LazyBoundary resetKey={Boolean(comparing)} errorMessage={t("The dialog could not be shown")} onError={() => setComparing(null)}>
          <CompareDialog images={comparing} onOpenChange={(open) => !open && setComparing(null)} />
        </LazyBoundary>
      ) : null}
    </div>
  )
}
