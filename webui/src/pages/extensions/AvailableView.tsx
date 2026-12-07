/** Available extensions tab: virtualized searchable/filterable third-party extension index. */
import { keepPreviousData, useMutation, useQuery } from "@tanstack/react-query"
import { useVirtualizer } from "@tanstack/react-virtual"
import { Check, Download, ExternalLink, Loader2, Package, Star } from "@/components/icons"
import type { TFunction } from "i18next"
import { useLayoutEffect, useMemo, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { api } from "@/api/endpoints"
import { useLoadFailure } from "@/api/load-failure"
import { queryClient } from "@/api/queries"
import { useRouteParams, useRouteSearch } from "@/app/route-params"
import { LoadFailed, SkeletonRows } from "@/components/LoadFailed"
import { SearchInput } from "@/components/SearchInput"
import { Segmented } from "@/components/Segmented"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Empty, EmptyContent, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "@/components/ui/empty"
import { Input } from "@/components/ui/input"
import { FIELD_BUTTON_CLASS, OptionSelect } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { Toggle } from "@/components/ui/toggle"
import { requestServerCommand } from "@/features/server-control/server-control"
import { cn } from "@/lib/utils"
import { safeUrl } from "@/ui/rich-text"
import {
  adminErrorMessage, DEFAULT_HIDDEN_TAGS, entryTags, extensionKeys, type ExtensionIndex, filterIndex, formatDate,
  type IndexEntry, type IndexSort, installedQuery, RECENT_SINCE, SORT_LABELS, SORTS,
} from "./extensions-model"

const tagTitle = (tag: string, tags: Record<string, string>, t: TFunction) => (tag === "installed" ? t("extensions that are already installed") : tags[tag] || undefined)
const AVAILABLE_PARAMS = { q: "", sort: "newest", recent: "1", tags: [...DEFAULT_HIDDEN_TAGS].sort().join(","), tagmode: "hide", match: "any" }
const FILTER_KEYS = ["recent", "tags", "tagmode", "match"] as const
const LOADED_INDEX_KEY = "remi-extension-index"

const readRememberedUrl = () => { try { return sessionStorage.getItem(LOADED_INDEX_KEY) || null } catch { return null } }
const saveRememberedUrl = (url: string) => { try { sessionStorage.setItem(LOADED_INDEX_KEY, url) } catch { /* ignore */ } }

function EntryRow({ entry, tags, access, installing, onInstall }: { entry: IndexEntry; tags: Record<string, string>; access: boolean; installing: boolean; onInstall: () => void }) {
  const { t, i18n } = useTranslation()
  const updated = formatDate(entry.commit_time, i18n.language)
  return (
    <div className="flex gap-3 border-b px-1 py-3">
      <div className="min-w-0 flex-1">
        <a href={safeUrl(entry.url) ?? undefined} target="_blank" rel="noreferrer noopener" className="inline-flex items-center gap-1 text-sm font-medium underline-offset-2 hover:underline">
          {entry.name}<ExternalLink className="size-3 text-muted-foreground" aria-hidden />
        </a>
        {entry.description ? <p title={entry.description} className="mt-0.5 line-clamp-2 text-[0.8rem] text-muted-foreground">{entry.description}</p> : null}
        <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-xs text-muted-foreground">
          {entryTags(entry).map((tag) => <Badge key={tag} variant="outline" className="h-4.5 px-1.5 text-[0.6875rem] font-normal" title={tagTitle(tag, tags, t)}>{tag}</Badge>)}
          {entry.stars ? <span className="inline-flex items-center gap-0.5 tabular-nums"><Star className="size-3" aria-hidden /><span className="sr-only">{t("Stars")}</span>{entry.stars}</span> : null}
          {updated ? <span>{t("Updated {{date}}", { date: updated })}</span> : null}
          {entry.added ? <span>{t("Added {{date}}", { date: entry.added })}</span> : null}
        </div>
      </div>
      <div className="flex shrink-0 items-start pt-0.5">
        {entry.installed ? (
          <Badge variant="secondary" className="gap-1"><Check aria-hidden />{t("Installed")}</Badge>
        ) : (
          <Button size="sm" variant="outline" disabled={!access || installing} onClick={onInstall} aria-label={t("Install {{name}}", { name: entry.name })}>
            {installing ? <Loader2 className="animate-spin" aria-hidden /> : <Download aria-hidden />}{t("Install")}
          </Button>
        )}
      </div>
    </div>
  )
}

function IndexList({ items, tags, access, onClearFilters }: { items: IndexEntry[]; tags: Record<string, string>; access: boolean; onClearFilters?: () => void }) {
  "use no memo"
  const { t } = useTranslation()
  const list = useRef<HTMLDivElement>(null)
  const [scrollRoot, setScrollRoot] = useState<HTMLElement | null>(null)
  const [margin, setMargin] = useState(0)
  const [installing, setInstalling] = useState<ReadonlySet<string>>(new Set())
  const empty = !items.length

  useLayoutEffect(() => {
    const el = list.current
    if (!el) return
    const root = el.closest<HTMLElement>("[data-scroll-root]") ?? (document.scrollingElement as HTMLElement | null) ?? document.documentElement
    setScrollRoot(root)
    const measure = () => setMargin(Math.max(0, Math.round(el.getBoundingClientRect().top - root.getBoundingClientRect().top + root.scrollTop)))
    measure()
    const obs = new ResizeObserver(measure)
    obs.observe(root)
    if (root.firstElementChild) obs.observe(root.firstElementChild)
    return () => obs.disconnect()
  }, [empty])

  // oxlint-disable-next-line react/incompatible-library
  const virtualizer = useVirtualizer({
    count: items.length, getScrollElement: () => scrollRoot, estimateSize: () => 92, overscan: 8, scrollMargin: margin, getItemKey: (i) => items[i]?.url ?? i,
  })

  const install = async (entry: IndexEntry) => {
    setInstalling((s) => new Set(s).add(entry.url))
    try {
      const info = await api.extensions.install({ url: entry.url })
      queryClient.setQueriesData<ExtensionIndex>({ queryKey: ["extensions", "index"] }, (data) =>
        data ? { ...data, items: data.items.map((it) => (it.url === entry.url ? { ...it, installed: true } : it)) } : data,
      )
      void queryClient.invalidateQueries({ queryKey: extensionKeys.installed })
      toast.success(t("{{name}} is installed", { name: info.name }), {
        description: t("Reload the UI to load it."),
        action: { label: t("Reload UI"), onClick: () => requestServerCommand("reload") },
      })
    } catch (err) {
      toast.error(t("Could not install {{name}}", { name: entry.name }), { description: adminErrorMessage(err, t) })
    } finally {
      setInstalling((s) => { const next = new Set(s); next.delete(entry.url); return next })
    }
  }

  if (empty) {
    return (
      <Empty>
        <EmptyHeader>
          <EmptyMedia variant="icon"><Package aria-hidden /></EmptyMedia>
          <EmptyTitle>{t("Nothing matches")}</EmptyTitle>
          <EmptyDescription>{t("Change the search or the tag filters.")}</EmptyDescription>
        </EmptyHeader>
        {onClearFilters ? <EmptyContent><Button variant="outline" size="sm" onClick={onClearFilters}>{t("Clear filters")}</Button></EmptyContent> : null}
      </Empty>
    )
  }
  return (
    <div>
      <div ref={list} role="list" aria-label={t("Available extensions")} className="relative" style={{ height: virtualizer.getTotalSize() }}>
        {virtualizer.getVirtualItems().map((row) => {
          const entry = items[row.index]
          return entry ? (
            <div key={row.key} ref={virtualizer.measureElement} data-index={row.index} role="listitem" aria-posinset={row.index + 1} aria-setsize={items.length} className="absolute inset-x-0 top-0" style={{ transform: `translateY(${row.start - margin}px)` }}>
              <EntryRow entry={entry} tags={tags} access={access} installing={installing.has(entry.url)} onInstall={() => void install(entry)} />
            </div>
          ) : null
        })}
      </div>
    </div>
  )
}

export function AvailableView() {
  const { t } = useTranslation()
  const installed = useQuery(installedQuery)
  const installedFailure = useLoadFailure(installed)
  const defaultUrl = installed.data?.index_url ?? ""
  const access = installed.data?.access ?? false
  const [urlDraft, setUrlDraft] = useState<string | null>(readRememberedUrl)
  const [url, setUrl] = useState<string | null>(readRememberedUrl)
  const [params, setParams] = useRouteParams(AVAILABLE_PARAMS)
  const [query, setQuery] = useRouteSearch(params.q, (q) => setParams({ q }))
  const tagSet = useMemo<ReadonlySet<string>>(() => new Set(params.tags.split(",").filter(Boolean)), [params.tags])
  const tagMode = params.tagmode === "show" ? "show" : "hide"
  const match = params.match === "all" ? "all" : "any"
  const sort: IndexSort = (SORTS as readonly string[]).includes(params.sort) ? (params.sort as IndexSort) : "newest"
  const recentOnly = params.recent !== "0"
  const source = url ?? defaultUrl

  const index = useQuery({
    queryKey: extensionKeys.index(source),
    queryFn: ({ signal }) => api.extensions.index({ url: source }, signal),
    enabled: Boolean(source) && access && url !== null,
    staleTime: 10 * 60_000,
    placeholderData: keepPreviousData,
  })
  const indexFailure = useLoadFailure(index)
  const reload = useMutation({
    mutationFn: () => api.extensions.index({ url: source, refresh: true }),
    onSuccess: (data) => queryClient.setQueryData(extensionKeys.index(source), data),
    onError: (err) => toast.error(t("Could not load the index"), { description: adminErrorMessage(err, t) }),
  })
  const items = useMemo(() => (index.data ? filterIndex(index.data.items, { query, tags: tagSet, tagMode, match, sort, recentOnly }) : []), [index.data, query, tagSet, tagMode, match, sort, recentOnly])
  const allTags = index.data ? Object.keys(index.data.tags).sort() : []
  const filtered = query.trim() !== "" || FILTER_KEYS.some((k) => params[k] !== AVAILABLE_PARAMS[k])

  return (
    <div className="flex flex-col gap-3">
      <form className="flex flex-wrap items-center gap-2" onSubmit={(e) => { e.preventDefault(); const next = (urlDraft ?? defaultUrl).trim(); if (next) saveRememberedUrl(next); if (next === source && url !== null) reload.mutate(); else setUrl(next) }}>
        <label htmlFor="index-url" className="sr-only">{t("Extension index URL")}</label>
        <Input id="index-url" type="url" value={urlDraft ?? defaultUrl} onChange={(e) => setUrlDraft(e.target.value)} className="min-w-64 flex-1 font-mono text-xs" disabled={!access} />
        <Button type="submit" disabled={!access || index.isFetching || reload.isPending}>
          {index.isFetching || reload.isPending ? <Loader2 className="animate-spin" aria-hidden /> : <Download aria-hidden />}
          {url === null ? t("Load index") : t("Reload index")}
        </Button>
        <p className="basis-full text-xs text-muted-foreground">{t("This index is maintained by third parties. Please verify an extension before installing it.")}</p>
      </form>

      {installedFailure ? (
        <LoadFailed error={installedFailure.error} retrying={installedFailure.retrying} message={adminErrorMessage(installedFailure.error, t)} onRetry={() => void installed.refetch()} />
      ) : installed.isPending ? (
        <Skeleton className="h-40 w-full" aria-busy="true" />
      ) : !access ? null : url === null ? (
        <Empty>
          <EmptyHeader>
            <EmptyMedia variant="icon"><Package aria-hidden /></EmptyMedia>
            <EmptyTitle>{t("Browse the extension index")}</EmptyTitle>
            <EmptyDescription>{t("Load the index to search extensions by name, description and tags.")}</EmptyDescription>
          </EmptyHeader>
        </Empty>
      ) : indexFailure ? (
        <LoadFailed error={indexFailure.error} retrying={indexFailure.retrying} message={adminErrorMessage(indexFailure.error, t)} onRetry={() => void index.refetch()} />
      ) : !index.data ? (
        <SkeletonRows count={5} rowClassName="h-20 w-full" />
      ) : (
        <>
          <div className="flex flex-wrap items-center gap-2">
            <SearchInput value={query} onValueChange={setQuery} placeholder={t("Search extensions")} aria-label={t("Search extensions")} wrapperClassName="max-w-sm min-w-48 flex-1" className="text-base md:text-sm" />
            <OptionSelect<IndexSort> size="sm" options={SORTS.map((v) => ({ value: v, label: t(SORT_LABELS[v]) }))} value={sort} onValueChange={(v) => setParams({ sort: v })} aria-label={t("Sort order")} className="min-w-40" />
            <Toggle size="sm" pressed={recentOnly} onPressedChange={(p) => setParams({ recent: p ? "1" : "0" })} title={t("Only extensions updated after {{date}}", { date: RECENT_SINCE })} className={cn(FIELD_BUTTON_CLASS, "h-7 px-2 text-xs")}>{t("2025+")}</Toggle>
            <span className="ml-auto text-xs text-muted-foreground tabular-nums" role="status" aria-live="polite">{t("{{shown}} of {{count}} extensions", { shown: items.length, count: index.data.items.length })}</span>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Segmented size="sm" aria-label={t("Tag filter")} options={[{ value: "hide", label: t("Hide tagged") }, { value: "show", label: t("Only tagged") }]} value={tagMode} onValueChange={(tagmode) => setParams({ tagmode })} />
            <Segmented size="sm" aria-label={t("Tag matching")} options={[{ value: "any", label: t("Any tag") }, { value: "all", label: t("All tags") }]} value={match} onValueChange={(next) => setParams({ match: next })} />
            <div role="group" aria-label={t("Tags")} className="flex flex-wrap gap-1">
              {allTags.map((tag) => (
                <Toggle
                  key={tag} size="sm" variant="outline" pressed={tagSet.has(tag)} title={tagTitle(tag, index.data.tags, t)}
                  className={cn("h-6 px-2 text-xs", tagSet.has(tag) && tagMode === "hide" && "line-through")}
                  onPressedChange={(p) => { const next = new Set(tagSet); if (p) next.add(tag); else next.delete(tag); setParams({ tags: [...next].sort().join(",") }) }}
                >
                  {tag}
                </Toggle>
              ))}
            </div>
          </div>
          <IndexList items={items} tags={index.data.tags} access={access} onClearFilters={filtered ? () => { setQuery(""); setParams(Object.fromEntries(["q", ...FILTER_KEYS].map((k) => [k, undefined]))) } : undefined} />
        </>
      )}
    </div>
  )
}
