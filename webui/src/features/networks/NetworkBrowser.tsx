/** Network browser shared by the Networks page and Generate drawer. */
import { useQuery } from "@tanstack/react-query"
import {
  ArrowDownAZ, ArrowDownWideNarrow, ArrowUpAZ, ArrowUpNarrowWide, Check, CircleAlert,
  Ellipsis, FolderTree as FolderTreeIcon, LayoutGrid, List, Loader2, RefreshCw, Search, ShieldCheck, X,
} from "@/components/icons"
import { type ReactNode, type Ref, Suspense, useEffect, useImperativeHandle, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { api } from "@/api/endpoints"
import { useLoadFailure } from "@/api/load-failure"
import { queryClient } from "@/api/queries"
import type { NetworkItem, NetworkKind } from "@/api/types"
import { FadeStrip } from "@/components/FadeStrip"
import { FitTabsList } from "@/components/FitTabsList"
import { useFocusAfterRetry } from "@/components/focus-after-retry"
import { LoadFailed } from "@/components/LoadFailed"
import { SearchInput } from "@/components/SearchInput"
import { Button } from "@/components/ui/button"
import {
  DropdownMenu, DropdownMenuContent, DropdownMenuGroup, DropdownMenuItem, DropdownMenuLabel,
  DropdownMenuRadioGroup, DropdownMenuRadioItem, DropdownMenuSeparator, DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import { Empty, EmptyContent, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "@/components/ui/empty"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { ResizableHandle, ResizablePanel, ResizablePanelGroup } from "@/components/ui/resizable"
import { Skeleton } from "@/components/ui/skeleton"
import { Tabs, TabsTrigger } from "@/components/ui/tabs"
import { PRESSED_TINT_CLASS, Toggle } from "@/components/ui/toggle"
import { errorText, failureText } from "@/features/errors/error-text"
import { presetLabel } from "@/features/model-bar/model-options"
import { isTyping } from "@/lib/keyboard"
import { modalOpen } from "@/lib/modal-open"
import { retryableLazy } from "@/lib/retryable-lazy"
import { useActionMutation } from "@/lib/use-action-mutation"
import { useDebouncedValue } from "@/lib/use-debounced-value"
import { useFittingPlaceholder } from "@/lib/use-fitting-placeholder"
import { useMediaQuery } from "@/lib/use-media-query"
import { cn } from "@/lib/utils"
import { applyItem, copyPath, type MenuAnchor, openFolder, useActiveTest, useNetworkSettings } from "./actions"
import { FolderTree } from "./FolderTree"
import { ItemMenu, type MenuCommand } from "./ItemMenu"
import type { ItemAction } from "./NetworkCard"
import { type GridHandle, NetworkGrid } from "./NetworkGrid"
import { usePromptTarget } from "./prompt-target"
import { facetsQuery, type IndexRange, kindsQuery, type ListParams, useNetworkWindow } from "./queries"
import { type CardSize, type SortKey, type SortOrder, type Surface, TREE_WIDTH, useNetworksUi, useSurface } from "./store"

export type BrowserHandle = { focusSearch: () => void }
type DialogType = "metadata" | "edit" | "preview"
type DialogState = { type: DialogType; item: NetworkItem } | null

const MetadataDialog = retryableLazy(() => import("./MetadataDialog").then((m) => ({ default: m.MetadataDialog })))
const EditMetadataDialog = retryableLazy(() => import("./MetadataDialog").then((m) => ({ default: m.EditMetadataDialog })))
const PreviewDialog = retryableLazy(() => import("./PreviewDialog").then((m) => ({ default: m.PreviewDialog })))

const KIND_LABELS: Record<string, string> = {
  lora: "LoRA",
  embeddings: "Textual Inversion",
  checkpoints: "Checkpoints",
  vae: "VAE",
  text_encoders: "Text Encoders",
}
const NUMERIC_SORTS: ReadonlySet<SortKey> = new Set(["date", "created", "size"])

function Chip({ on, onClick, children, label }: { on: boolean; onClick: () => void; children: ReactNode; label?: string }) {
  return (
    <button
      type="button"
      aria-pressed={on}
      aria-label={label}
      onClick={onClick}
      className={cn(
        "inline-flex h-6 shrink-0 items-center gap-1 rounded-md border border-border px-2.5 text-xs whitespace-nowrap text-muted-foreground transition-colors outline-none select-none hover:bg-muted hover:text-foreground focus-visible:ring-3 focus-visible:ring-focus-ring aria-pressed:border-primary/40",
        PRESSED_TINT_CLASS,
      )}
    >
      {on ? <Check className="size-3 text-primary" aria-hidden /> : null}
      {children}
    </button>
  )
}

function PanePlaceholder({
  icon,
  iconClass,
  title,
  description,
  titleAttr,
  role,
  busy,
  action,
  retrying = false,
}: {
  icon: ReactNode
  iconClass?: string
  title: string
  description?: string
  titleAttr?: string
  role?: "alert"
  busy?: boolean
  action?: ReactNode
  retrying?: boolean
}) {
  const focusAfterRetry = useFocusAfterRetry<HTMLDivElement>(retrying)
  return (
    <div ref={role ? focusAfterRetry : undefined} className="flex h-full items-center justify-center p-6" role={role} aria-busy={busy || undefined}>
      <Empty className="max-w-sm border-0">
        <EmptyHeader>
          <EmptyMedia variant="icon" className={iconClass}>{icon}</EmptyMedia>
          <EmptyTitle>{title}</EmptyTitle>
          {description ? <EmptyDescription className="line-clamp-3 [overflow-wrap:anywhere]" title={titleAttr}>{description}</EmptyDescription> : null}
        </EmptyHeader>
        {action ? <EmptyContent>{action}</EmptyContent> : null}
      </Empty>
    </div>
  )
}

function SortMenu({ sort, order, onChange }: { sort: SortKey; order: SortOrder; onChange: (sort: SortKey, order: SortOrder) => void }) {
  const { t } = useTranslation()
  const labels: Record<SortKey, string> = { name: t("Name"), path: t("Path"), created: t("Date created"), date: t("Date modified"), size: t("Size") }
  const numeric = NUMERIC_SORTS.has(sort)
  const Icon = numeric ? (order === "asc" ? ArrowUpNarrowWide : ArrowDownWideNarrow) : order === "asc" ? ArrowDownAZ : ArrowUpAZ
  return (
    <DropdownMenu>
      <DropdownMenuTrigger render={<Button variant="ghost" size="sm" className="gap-1.5 text-muted-foreground" aria-label={t("Sort: {{key}}", { key: labels[sort] })} />}>
        <Icon aria-hidden />
        <span className="hidden @lg/browser:inline">{labels[sort]}</span>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-44">
        <DropdownMenuGroup>
          <DropdownMenuLabel>{t("Sort by")}</DropdownMenuLabel>
          <DropdownMenuRadioGroup value={sort} onValueChange={(v) => onChange(v as SortKey, NUMERIC_SORTS.has(v as SortKey) ? "desc" : "asc")}>
            {(Object.keys(labels) as SortKey[]).map((key) => <DropdownMenuRadioItem key={key} value={key}>{labels[key]}</DropdownMenuRadioItem>)}
          </DropdownMenuRadioGroup>
        </DropdownMenuGroup>
        <DropdownMenuSeparator />
        <DropdownMenuGroup>
          <DropdownMenuRadioGroup value={order} onValueChange={(v) => onChange(sort, v as SortOrder)}>
            <DropdownMenuRadioItem value="asc">{numeric ? t("Smallest / oldest first") : t("A to Z")}</DropdownMenuRadioItem>
            <DropdownMenuRadioItem value="desc">{numeric ? t("Largest / newest first") : t("Z to A")}</DropdownMenuRadioItem>
          </DropdownMenuRadioGroup>
        </DropdownMenuGroup>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

type BrowserProps = {
  surface: Surface
  form: string
  toolbarEnd?: ReactNode
  tabsEnd?: ReactNode
  toastOnApply?: boolean
  className?: string
  ref?: Ref<BrowserHandle>
}

export function NetworkBrowser({ surface, form, toolbarEnd, tabsEnd, toastOnApply, className, ref }: BrowserProps) {
  const { t, i18n } = useTranslation()
  const kindTitle = (k: Pick<NetworkKind, "id" | "title">) => (k.id in KIND_LABELS ? t(KIND_LABELS[k.id]!) : t(k.title, { ns: "server" }))
  const state = useSurface(surface)
  const update = useNetworksUi((s) => s.update)
  const setKindFilter = useNetworksUi((s) => s.setKindFilter)
  const treeWidth = useNetworksUi((s) => s.treeWidth)
  const setTreeWidth = useNetworksUi((s) => s.setTreeWidth)
  const settings = useNetworkSettings()
  const target = usePromptTarget()
  const wide = useMediaQuery("(min-width: 64rem)")
  const searchRef = useRef<HTMLInputElement>(null)
  const gridRef = useRef<GridHandle>(null)
  const searchPlaceholder = useFittingPlaceholder(searchRef, [t("Search names, folders, tags…"), t("Search…")])
  const [dialog, setDialogState] = useState<DialogState>(null)
  const [mounted, setMounted] = useState<ReadonlySet<DialogType>>(() => new Set())
  const setDialog = (next: DialogState) => {
    if (next && !mounted.has(next.type)) setMounted(new Set([...mounted, next.type]))
    setDialogState(next)
  }
  const [menu, setMenu] = useState<{ item: NetworkItem; anchor: MenuAnchor } | null>(null)
  const [announcement, setAnnouncement] = useState("")
  const [search, setSearch] = useState(state.query)
  useImperativeHandle(ref, () => ({ focusSearch: () => searchRef.current?.focus() }), [])

  const kinds = useQuery(kindsQuery)
  const kindsFailure = useLoadFailure(kinds)
  const kindList = kinds.data ?? []
  const kind = kindList.find((c) => c.id === state.kind) ?? kindList[0]
  const kindId = kind?.id ?? state.kind

  const debounced = useDebouncedValue(search, 180)
  const written = useRef(debounced)
  useEffect(() => {
    if (debounced === written.current) return
    written.current = debounced
    if (debounced !== useNetworksUi.getState().surfaces[surface].query) update(surface, { query: debounced })
  }, [debounced, surface, update])
  const [prevQuery, setPrevQuery] = useState(state.query)
  if (state.query !== prevQuery) {
    setPrevQuery(state.query)
    if (state.query !== search) setSearch(state.query)
  }
  useEffect(() => {
    written.current = state.query
  }, [state.query])

  const query = state.query.trim().replace(/\s+/g, " ")
  const folder = state.folder[kindId] ?? ""
  const archs = state.archs[kindId] ?? []
  const compatible = state.compatible[kindId] ?? (kindId === "lora" && settings.presetFilter)
  const sort = state.sort ?? settings.defaultSort.sort
  const order = state.order ?? (state.sort ? "asc" : settings.defaultSort.order)
  const params: ListParams = { q: query, folder, archs, compatible, sort, order }
  const gridKey = `${kindId}\u0000${JSON.stringify(params)}`
  const [seen, setSeen] = useState<IndexRange & { key: string }>({ key: gridKey, start: 0, end: 0 })
  const settled = useDebouncedValue(seen, 120)
  const list = useNetworkWindow(kindId, params, settled.key === gridKey ? settled : { start: 0, end: 0 }, Boolean(kind))
  const facets = useQuery({ ...facetsQuery(kindId, { q: query, folder, archs, compatible }), enabled: Boolean(kind) })
  const facetsFailure = useLoadFailure(facets)
  const { items, total } = list
  const isActive = useActiveTest(kind, form)
  const currentArch = facets.data?.current_arch

  const refresh = useActionMutation({
    mutationFn: () => api.networks.refresh(kindId),
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: ["networks"] }),
    error: t("Could not refresh"),
    formatError: failureText,
  })
  const retry = () => {
    if (kinds.isError) void kinds.refetch()
    if (list.isError || !kinds.isError) list.refetch()
    if (facets.isError) void facets.refetch()
  }

  const filtered = Boolean(query.trim() || folder || archs.length || compatible)
  const clearFilters = () => {
    setSearch("")
    written.current = ""
    update(surface, { query: "" })
    setKindFilter(surface, "folder", kindId, undefined)
    setKindFilter(surface, "archs", kindId, undefined)
    setKindFilter(surface, "compatible", kindId, kindId === "lora" && settings.presetFilter ? false : undefined)
  }

  const apply = (item: NetworkItem) => {
    if (!kind) return
    const outcome = applyItem(item, kind, form, target)
    if (!outcome) return
    const message =
      kind.action === "checkpoint"
        ? t("Loading {{name}}", { name: item.title })
        : kind.action === "module"
          ? outcome.added ? t("{{name}} added to the modules", { name: item.title }) : t("{{name}} removed from the modules", { name: item.title })
          : outcome.added
            ? outcome.target === "negative" ? t("{{name}} added to the negative prompt", { name: item.title }) : t("{{name}} added to the prompt", { name: item.title })
            : t("{{name}} removed from the prompt", { name: item.title })
    setAnnouncement(message)
    if (toastOnApply || kind.action !== "prompt") toast(message, { duration: 1800 })
  }

  const onAction = (action: ItemAction, item: NetworkItem, anchor: MenuAnchor) =>
    action === "menu" ? setMenu({ item, anchor }) : setDialog({ type: action, item })

  const onCommand = (command: MenuCommand, item: NetworkItem) => {
    setMenu(null)
    if (command === "apply") apply(item)
    else if (command === "copy") void copyPath(item)
    else if (command === "folder") void openFolder(item)
    else setDialog({ type: command, item })
  }

  const onKeyDown = (event: React.KeyboardEvent) => {
    if (event.key !== "/" || event.ctrlKey || event.metaKey || event.altKey) return
    if (modalOpen() || isTyping(event.target)) return
    event.preventDefault()
    searchRef.current?.focus()
  }

  const errorBox = (title: string, error: unknown, retrying = false) => {
    const desc = error ? errorText(error, {}, i18n.language) : undefined
    return (
      <PanePlaceholder
        role="alert"
        busy={retrying}
        retrying={retrying}
        icon={<CircleAlert aria-hidden />}
        iconClass="text-destructive"
        title={title}
        description={desc}
        titleAttr={desc}
        action={
          <Button variant="outline" size="sm" disabled={retrying} focusableWhenDisabled onClick={retry}>
            {retrying ? <Loader2 className="animate-spin" aria-hidden /> : <RefreshCw aria-hidden />}
            {t("Retry")}
          </Button>
        }
      />
    )
  }

  const showTree = state.tree && wide && surface === "page"
  const folderTree = facetsFailure ? (
    <LoadFailed error={facetsFailure.error} retrying={facetsFailure.retrying} onRetry={() => void facets.refetch()} className="px-2" />
  ) : facets.data ? (
    <FolderTree folders={facets.data.folders} total={facets.data.folder_total ?? facets.data.total} selected={folder} onSelect={(path) => setKindFilter(surface, "folder", kindId, path || undefined)} />
  ) : (
    <div className="flex flex-col gap-1.5 p-2" aria-hidden>{Array.from({ length: 6 }, (_, i) => <Skeleton key={i} className="h-5" />)}</div>
  )

  const archFacets = facets.data?.archs ?? []
  const sizes: { value: CardSize; label: string }[] = [{ value: "s", label: t("Small cards") }, { value: "m", label: t("Medium cards") }, { value: "l", label: t("Large cards") }]

  const results = (
    <div className="relative flex h-full min-h-0 min-w-0 flex-1 flex-col">
      {kindsFailure ? (
        errorBox(t("Could not load the network kinds"), kindsFailure.error, kindsFailure.retrying)
      ) : list.failure && kind ? (
        errorBox(t("Could not load {{kind}}", { kind: kindTitle(kind) }), list.failure.error, list.failure.retrying)
      ) : list.isPending || !kind ? (
        <div className="grid grid-cols-[repeat(auto-fill,minmax(9rem,1fr))] gap-2.5 p-2" role="status" aria-busy="true" aria-label={t("Loading…")}>
          {Array.from({ length: 12 }, (_, i) => <Skeleton key={i} className="aspect-3/4 rounded-md" />)}
        </div>
      ) : list.refreshFailure && total === 0 ? (
        errorBox(t("Could not load {{kind}}", { kind: kindTitle(kind) }), list.refreshFailure.error, list.refreshFailure.retrying)
      ) : total === 0 ? (
        <PanePlaceholder
          icon={<Search aria-hidden />}
          title={filtered ? t("Nothing matches") : t("No {{kind}} found", { kind: kindTitle(kind) })}
          description={filtered ? t("Try other words, or clear the filters.") : t("Put files into the model folder, then refresh.")}
          action={filtered ? <Button variant="outline" size="sm" onClick={clearFilters}>{t("Clear filters")}</Button> : undefined}
        />
      ) : (
        <>
          {list.refreshFailure || kinds.isError ? (
            <LoadFailed error={list.refreshFailure?.error ?? kinds.error} retrying={Boolean(list.refreshFailure?.retrying) || (kinds.isError && kinds.isFetching)} onRetry={retry} className="shrink-0 px-3 py-1.5" />
          ) : null}
          <NetworkGrid
            key={gridKey}
            ref={gridRef}
            items={items}
            total={total}
            kind={kind}
            view={state.view}
            size={state.size}
            isActive={isActive}
            currentArch={currentArch}
            onRangeChange={(next) => setSeen((old) => (old.key === gridKey && old.start === next.start && old.end === next.end ? old : { key: gridKey, ...next }))}
            onApply={apply}
            onAction={onAction}
            label={kindTitle(kind)}
            className="flex-1 pt-0"
          />
        </>
      )}
      {list.isFetching && !list.isPending && !list.failure ? <Loader2 className="pointer-events-none absolute top-2 right-3 size-4 animate-spin text-muted-foreground" aria-hidden /> : null}
    </div>
  )

  return (
    <div onKeyDown={onKeyDown} className={cn("@container/browser flex min-h-0 flex-col", className)}>
      <div className="flex flex-col gap-2 border-b px-3 pt-2 pb-2">
        <div className="flex min-w-0 items-center gap-3">
          {kindList.length > 0 ? (
            <Tabs value={kindId} onValueChange={(v) => update(surface, { kind: String(v) })} className="min-w-0 flex-1">
              <FitTabsList aria-label={t("Network kinds")} variant="line" className="h-8" options={kindList.map((c) => ({ value: c.id, label: kindTitle(c) }))} value={kindId} onValueChange={(v) => update(surface, { kind: v })}>
                {kindList.map((c) => <TabsTrigger key={c.id} value={c.id} className="flex-none px-2 text-[0.8rem]">{kindTitle(c)}</TabsTrigger>)}
              </FitTabsList>
            </Tabs>
          ) : kinds.isPending ? <Skeleton className="h-8 w-64" /> : <div aria-hidden className="h-8 min-w-0 flex-1" />}
          {tabsEnd}
        </div>
        <div className="flex items-center gap-1">
          <SearchInput
            ref={searchRef}
            value={search}
            onValueChange={setSearch}
            escapeClears
            clearLabel={t("Clear search")}
            shortcut="/"
            endAddon={!list.isPending ? <span className="text-[0.6875rem] text-muted-foreground tabular-nums">{total.toLocaleString(i18n.language)}</span> : undefined}
            placeholder={searchPlaceholder}
            aria-label={t("Search networks")}
            aria-keyshortcuts="/"
            wrapperClassName="min-w-32 flex-1 basis-48"
            className="text-base md:text-sm"
          />
          <SortMenu sort={sort} order={order} onChange={(s, o) => update(surface, { sort: s, order: o })} />
          <div role="group" aria-label={t("View")} className="inline-flex items-center">
            <Toggle size="sm" className="rounded-r-none px-2" aria-label={t("Grid")} title={t("Grid")} pressed={state.view === "grid"} onPressedChange={(on) => on && update(surface, { view: "grid" })}><LayoutGrid /></Toggle>
            <Toggle size="sm" className="rounded-l-none px-2" aria-label={t("List")} title={t("List")} pressed={state.view === "list"} onPressedChange={(on) => on && update(surface, { view: "list" })}><List /></Toggle>
          </div>
          {surface === "page" && wide ? (
            <Toggle size="sm" className="px-0" aria-label={t("Folder tree")} title={t("Folder tree")} pressed={state.tree} onPressedChange={(tree) => update(surface, { tree })}><FolderTreeIcon /></Toggle>
          ) : (
            <Popover>
              <PopoverTrigger render={<Button variant="ghost" size="icon-sm" aria-label={t("Folders")} title={t("Folders")} className={cn(folder && "text-primary")} />}><FolderTreeIcon /></PopoverTrigger>
              <PopoverContent aria-label={t("Folders")} align="end" className="max-h-[min(60dvh,var(--available-height))] w-72 overflow-y-auto p-1">{folderTree}</PopoverContent>
            </Popover>
          )}
          <DropdownMenu>
            <DropdownMenuTrigger render={<Button variant="ghost" size="icon-sm" aria-label={t("View options")} title={t("View options")} />}>
              {refresh.isPending ? <Loader2 className="animate-spin" /> : <Ellipsis />}
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" className="w-44">
              {state.view === "grid" ? (
                <>
                  <DropdownMenuGroup>
                    <DropdownMenuLabel>{t("Card size")}</DropdownMenuLabel>
                    <DropdownMenuRadioGroup value={state.size} onValueChange={(v) => update(surface, { size: v as CardSize })}>
                      {sizes.map((s) => <DropdownMenuRadioItem key={s.value} value={s.value}>{s.label}</DropdownMenuRadioItem>)}
                    </DropdownMenuRadioGroup>
                  </DropdownMenuGroup>
                  <DropdownMenuSeparator />
                </>
              ) : null}
              <DropdownMenuItem disabled={refresh.isPending} onClick={() => refresh.mutate()}>{t("Refresh")}</DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
          {toolbarEnd}
        </div>
        {kind && (archFacets.length > 1 || folder || compatible || (archFacets.length === 1 && archFacets[0]!.id !== "unknown")) ? (
          <FadeStrip active={kindId} className="-mx-3 flex items-center gap-1.5 px-3" role="group" aria-label={t("Filters")}>
            {kind.action === "prompt" || kind.action === "checkpoint" ? (
              <Chip on={compatible} onClick={() => setKindFilter(surface, "compatible", kindId, !compatible)}>
                <ShieldCheck className="size-3" aria-hidden />
                {currentArch ? t("For {{preset}}", { preset: presetLabel(currentArch) }) : t("Compatible")}
              </Chip>
            ) : null}
            {folder ? (
              <Chip on onClick={() => setKindFilter(surface, "folder", kindId, undefined)} label={t("Folder {{folder}}: remove the filter", { folder })}>
                {folder}
                <X className="size-3" aria-hidden />
              </Chip>
            ) : null}
            {archFacets.map((arch) => {
              const on = archs.includes(arch.id)
              return (
                <Chip key={arch.id} on={on} onClick={() => setKindFilter(surface, "archs", kindId, on ? archs.filter((a) => a !== arch.id) : [...archs, arch.id])}>
                  {arch.id === "unknown" ? t("Unknown") : presetLabel(arch.id)}
                  <span className="text-muted-foreground tabular-nums">{arch.count}</span>
                </Chip>
              )
            })}
            {filtered ? <Button variant="ghost" size="xs" className="ml-auto shrink-0 text-muted-foreground" onClick={clearFilters}>{t("Clear filters")}</Button> : null}
          </FadeStrip>
        ) : null}
      </div>

      {showTree ? (
        <ResizablePanelGroup orientation="horizontal" className="min-h-0 flex-1">
          <ResizablePanel id="tree" defaultSize={treeWidth} minSize={TREE_WIDTH.min} maxSize={TREE_WIDTH.max} groupResizeBehavior="preserve-pixel-size" onResize={(s) => s.inPixels > 0 && setTreeWidth(s.inPixels)}>
            <aside className="h-full overflow-y-auto px-1.5" aria-label={t("Folders")}>{folderTree}</aside>
          </ResizablePanel>
          <ResizableHandle aria-label={t("Resize the folder tree")} />
          <ResizablePanel id="items" minSize={240}>{results}</ResizablePanel>
        </ResizablePanelGroup>
      ) : (
        <div className="flex min-h-0 flex-1">{results}</div>
      )}
      <p className="sr-only" aria-live="polite" aria-atomic="true">{announcement}</p>

      <ItemMenu item={menu?.item ?? null} kind={kind} anchor={menu?.anchor ?? null} active={menu ? isActive(menu.item) : false} canOpenFolder={settings.canOpenFolders} onClose={() => setMenu(null)} onCommand={onCommand} />
      <Suspense fallback={null}>
        {mounted.has("metadata") ? <MetadataDialog item={dialog?.type === "metadata" ? dialog.item : null} open={dialog?.type === "metadata"} onOpenChange={(o) => !o && setDialog(null)} /> : null}
        {mounted.has("edit") ? <EditMetadataDialog item={dialog?.type === "edit" ? dialog.item : null} kind={kind} open={dialog?.type === "edit"} onOpenChange={(o) => !o && setDialog(null)} /> : null}
        {mounted.has("preview") ? <PreviewDialog item={dialog?.type === "preview" ? dialog.item : null} open={dialog?.type === "preview"} onOpenChange={(o) => !o && setDialog(null)} /> : null}
      </Suspense>
    </div>
  )
}
