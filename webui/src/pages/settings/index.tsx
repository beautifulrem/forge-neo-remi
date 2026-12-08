/** Settings page: schema-rendered virtualized list, search/filters, apply/discard, import/export, and System views. */
import { useQuery } from "@tanstack/react-query"
import { Download, Ellipsis, FileUp, ListTree, Lock, RefreshCw, Settings as SettingsIcon } from "@/components/icons"
import { type RefObject, Suspense, useCallback, useDeferredValue, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { useStore } from "zustand"
import { useLoadFailure } from "@/api/load-failure"
import { bootstrapQuery, optionsQuery } from "@/api/queries"
import { navigate, type Route } from "@/app/router"
import { RetryButton } from "@/components/LoadFailed"
import { PagePlaceholder } from "@/components/PagePlaceholder"
import { SearchInput } from "@/components/SearchInput"
import { Segmented } from "@/components/Segmented"
import { Button } from "@/components/ui/button"
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuSeparator, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { Sheet, SheetContent, SheetHeader, SheetTitle } from "@/components/ui/sheet"
import { Skeleton } from "@/components/ui/skeleton"
import { errorText } from "@/features/errors/error-text"
import { QUICKSETTINGS_KEY } from "@/features/quicksettings/pinned"
import { requestServerCommand } from "@/features/server-control/server-control"
import { useUnsaved } from "@/features/server-control/unsaved"
import { modalOpen } from "@/lib/modal-open"
import { retryableLazy } from "@/lib/retryable-lazy"
import { useFittingPlaceholder } from "@/lib/use-fitting-placeholder"
import { ApplyBar, EffectNotice } from "./ApplyBar"
import { ImportDialog } from "./ImportExport"
import { buildSettingsIndex, FILTER_MODES, type FilterMode, filterSettings, flattenRows, searchTerms, unsavedKeys } from "./settings-model"
import {
  applyChanges, discardChanges, downloadSettings, serverStatusQuery, setSettingsMode, setSettingsQuery, SETTINGS_OWNER,
  settingsForm, type SettingsView, syncSchema, SYSTEM_VIEWS, useSettingsEditor, useSettingsFilters, useSyncFiltersWithRoute,
} from "./settings-store"
import { SettingsList, type SettingsListHandle } from "./SettingsList"
import { SettingsNav } from "./SettingsNav"

const ServerView = retryableLazy(() => import("./system/ServerView").then((m) => ({ default: m.ServerView })))
const SysinfoView = retryableLazy(() => import("./system/SysinfoView").then((m) => ({ default: m.SysinfoView })))
const LicensesView = retryableLazy(() => import("./system/LicensesView").then((m) => ({ default: m.LicensesView })))

const FILTER_LABELS: Record<FilterMode, string> = { all: "All", changed: "Changed", unsaved: "Unsaved", pinned: "Pinned" }
const EMPTY: Record<string, unknown> = {}
const NONE: ReadonlySet<string> = new Set()
let mountedPages = 0

function routeFor(view: SettingsView, keep?: URLSearchParams, extra: Record<string, string> = {}): Route {
  const query = new URLSearchParams(extra)
  for (const k of ["q", "filter"]) { const v = keep?.get(k); if (v && !query.has(k)) query.set(k, v) }
  if (view !== "settings") query.set("view", view)
  return { name: "settings", query: query.size ? query : undefined }
}

function useShortcuts(onApply: () => void, search: RefObject<HTMLInputElement | null>) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && !e.altKey && e.key.toLowerCase() === "s") {
        e.preventDefault()
        if (!modalOpen()) onApply()
        return
      }
      if (e.key === "/" && !e.metaKey && !e.ctrlKey && !e.altKey && !modalOpen() && !(e.target as HTMLElement | null)?.closest("input, textarea, select, [contenteditable=true], .cm-editor")) {
        e.preventDefault()
        search.current?.focus()
        search.current?.select()
      }
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [onApply, search])
}

const SettingsSkeleton = () => (
  <div className="mx-auto flex w-full max-w-4xl flex-col gap-3 px-6 py-6" aria-busy="true">
    <Skeleton className="h-4 w-32" />
    {Array.from({ length: 6 }, (_, i) => <Skeleton key={i} className="h-20 w-full" />)}
  </div>
)

export default function SettingsPage({ route }: { route: Route }) {
  const { t, i18n } = useTranslation()
  const rawView = route.query?.get("view")
  const view: SettingsView = SYSTEM_VIEWS.some((v) => v.id === rawView) ? (rawView as SettingsView) : "settings"
  const options = useQuery(optionsQuery)
  const optionsFailure = useLoadFailure(options)
  const status = useQuery(serverStatusQuery)
  const bootstrap = useQuery(bootstrapQuery)
  const listRef = useRef<SettingsListHandle>(null)
  const searchRef = useRef<HTMLInputElement>(null)
  const searchHint = useFittingPlaceholder(searchRef, [t("Search settings by name, help or key"), t("Search settings")])

  const query = useSettingsFilters((s) => s.query)
  const mode = useSettingsFilters((s) => s.mode)
  useSyncFiltersWithRoute(route.query?.get("q") ?? null, route.query?.get("filter") ?? null)
  const [activeSection, setActiveSection] = useState<string | null>(null)
  const [navOpen, setNavOpen] = useState(false)
  const [importOpen, setImportOpen] = useState(false)
  const deferredQuery = useDeferredValue(query)

  useLayoutEffect(() => { if (options.data) syncSchema(options.data) }, [options.data])

  const schema = useSettingsEditor((s) => s.schema)
  const saved = useSettingsEditor((s) => s.saved)
  const values = useStore(settingsForm, (s) => s.values[SETTINGS_OWNER]) ?? EMPTY
  const index = useMemo(() => (schema ? buildSettingsIndex(schema) : null), [schema])
  const language = i18n.language
  const translate = useCallback((text: string) => t(text, { lng: language }), [t, language])
  const pinnedList = bootstrap.data?.options[QUICKSETTINGS_KEY]
  const pinned = useMemo(() => new Set(Array.isArray(pinnedList) ? (pinnedList as string[]) : []), [pinnedList])

  const filterValues = mode === "changed" || mode === "unsaved" ? values : EMPTY
  const filterSaved = mode === "unsaved" ? saved : EMPTY
  const filterDefaults = mode === "changed" ? schema?.defaults : undefined
  const filterPinned = mode === "pinned" ? pinned : NONE
  const sections = useMemo(
    () => (index ? filterSettings(index, { query: deferredQuery, mode, values: filterValues, saved: filterSaved, defaults: filterDefaults, pinned: filterPinned, translate }) : []),
    [index, deferredQuery, mode, filterValues, filterSaved, filterDefaults, filterPinned, translate],
  )
  const rows = useMemo(() => flattenRows(sections), [sections])
  const terms = useMemo(() => searchTerms(deferredQuery), [deferredQuery])
  const filtering = terms.length > 0 || mode !== "all"

  const inputKeys = useSettingsEditor((s) => s.inputs)
  const unsaved = useMemo(() => unsavedKeys(values, saved, new Set(inputKeys.keys())), [values, saved, inputKeys])
  const unsavedBySection = useMemo(() => {
    const map = new Map<string, number>()
    for (const key of unsaved) { const sec = index?.byKey.get(key)?.section.id; if (sec) map.set(sec, (map.get(sec) ?? 0) + 1) }
    return map
  }, [unsaved, index])

  const setUnsavedCount = useUnsaved((s) => s.set)
  useEffect(() => setUnsavedCount("settings", unsaved.length), [unsaved.length, setUnsavedCount])
  const unsavedRef = useRef(0)
  const tRef = useRef(t)
  useEffect(() => { unsavedRef.current = unsaved.length; tRef.current = t })
  useEffect(() => {
    mountedPages++
    return () => {
      mountedPages--
      const count = unsavedRef.current
      const tr = tRef.current
      setTimeout(() => {
        if (mountedPages > 0 || count === 0) return
        toast.info(tr("{{count}} settings changes are not applied yet", { count }), {
          id: "settings-unsaved",
          action: { label: tr("Review"), onClick: () => navigate(routeFor("settings", undefined, { filter: "unsaved" })) },
        })
      }, 0)
    }
  }, [])

  const initialSection = useRef(route.query?.get("section") ?? null)
  useEffect(() => {
    if (view !== "settings" || !initialSection.current || !rows.length) return
    const id = initialSection.current
    initialSection.current = null
    requestAnimationFrame(() => listRef.current?.scrollToSection(id))
  }, [view, rows.length])

  const apply = useCallback(async () => {
    if (!unsavedRef.current || useSettingsEditor.getState().applying) return
    const res = await applyChanges()
    if (!res.errors.length && !res.message) toast.success(t("Settings applied"), { id: "settings-apply" })
    else toast.error(t("Not every setting was applied"), { id: "settings-apply", description: res.message })
  }, [t])
  useShortcuts(() => void apply(), searchRef)

  const onSectionInView = useCallback((id: string | null) => setActiveSection(id), [])
  const nav = (
    <SettingsNav
      sections={sections} loading={!index} view={view} activeSection={activeSection} filtering={filtering} unsaved={unsavedBySection}
      onSection={(id) => {
        setNavOpen(false)
        if (view !== "settings") { initialSection.current = id; return navigate(routeFor("settings", route.query), { replace: true }) }
        listRef.current?.scrollToSection(id)
      }}
      onView={(next) => { setNavOpen(false); navigate(routeFor(next, route.query), { replace: true }) }}
    />
  )

  if (optionsFailure && !schema) {
    return (
      <PagePlaceholder icon={SettingsIcon} title="Settings unavailable" description={errorText(optionsFailure.error, {}, language)}>
        <RetryButton retrying={optionsFailure.retrying} onRetry={() => void options.refetch()} />
      </PagePlaceholder>
    )
  }

  return (
    <div className="flex h-full min-h-0">
      <aside className="hidden w-60 shrink-0 overflow-y-auto border-r bg-sidebar/50 lg:block xl:w-64">{nav}</aside>
      <Sheet open={navOpen} onOpenChange={setNavOpen}>
        <SheetContent side="left" className="w-[min(20rem,85vw)] overflow-y-auto p-0 pb-[env(safe-area-inset-bottom)] pl-[env(safe-area-inset-left)]">
          <SheetHeader className="border-b"><SheetTitle>{t("Settings sections")}</SheetTitle></SheetHeader>
          {nav}
        </SheetContent>
      </Sheet>

      <div className="relative flex min-w-0 flex-1 flex-col">
        {view === "settings" ? (
          <>
            <div className="flex flex-wrap items-center gap-2 border-b px-3 py-2 sm:px-4">
              <Button variant="ghost" size="icon-sm" className="lg:hidden" aria-label={t("Settings sections")} onClick={() => setNavOpen(true)}><ListTree /></Button>
              <SearchInput
                ref={searchRef} value={query} onValueChange={setSettingsQuery} escapeClears clearLabel={t("Clear search")} shortcut="/"
                placeholder={searchHint} aria-label={t("Search settings")} aria-controls="settings-results" wrapperClassName="max-w-md min-w-48 flex-1" className="text-base md:text-sm"
              />
              <Segmented
                options={FILTER_MODES.map((v) => ({ value: v, label: v === "unsaved" && unsaved.length ? `${t(FILTER_LABELS[v])} ${unsaved.length}` : t(FILTER_LABELS[v]) }))}
                value={mode} onValueChange={setSettingsMode} aria-label={t("Show")} size="sm" className="w-auto shrink-0"
              />
              <span className="sr-only" role="status" aria-live="polite">{filtering ? t("{{count}} settings found", { count: sections.reduce((n, s) => n + s.count, 0) }) : ""}</span>
              <DropdownMenu>
                <DropdownMenuTrigger render={<Button variant="ghost" size="icon-sm" className="ml-auto" aria-label={t("More actions")} />}><Ellipsis /></DropdownMenuTrigger>
                <DropdownMenuContent align="end" className="w-56">
                  <DropdownMenuItem onClick={() => downloadSettings(false)}><Download aria-hidden />{t("Export changed settings")}</DropdownMenuItem>
                  <DropdownMenuItem onClick={() => downloadSettings(true)}><Download aria-hidden />{t("Export all settings")}</DropdownMenuItem>
                  <DropdownMenuItem onClick={() => setImportOpen(true)}><FileUp aria-hidden />{t("Import settings…")}</DropdownMenuItem>
                  <DropdownMenuSeparator />
                  <DropdownMenuItem onClick={() => requestServerCommand("reload")}><RefreshCw aria-hidden />{t("Reload UI")}</DropdownMenuItem>
                </DropdownMenuContent>
              </DropdownMenu>
            </div>
            {status.data?.settings_frozen ? (
              <p role="status" className="flex items-center gap-2 border-b bg-muted/60 px-4 py-2 text-sm text-muted-foreground sm:px-6">
                <Lock className="size-4" aria-hidden />{t("Settings are read-only on this server (--freeze-settings).")}
              </p>
            ) : null}
            <EffectNotice />
            <div id="settings-results" className="min-h-0 flex-1">
              {schema && index ? (
                <SettingsList ref={listRef} rows={rows} terms={terms} onSectionInView={onSectionInView} onClearFilters={() => { setSettingsQuery(""); setSettingsMode("all") }} filtering={filtering} />
              ) : <SettingsSkeleton />}
            </div>
            <ApplyBar count={unsaved.length} onApply={() => void apply()} onDiscard={() => discardChanges()} reviewing={mode === "unsaved"} onReview={() => setSettingsMode(mode === "unsaved" ? "all" : "unsaved")} />
          </>
        ) : (
          <div className="min-h-0 flex-1 overflow-y-auto">
            <div className="flex items-center gap-2 px-3 pt-2 lg:hidden">
              <Button variant="ghost" size="sm" onClick={() => setNavOpen(true)}><ListTree aria-hidden />{t("Settings sections")}</Button>
            </div>
            <Suspense fallback={<SettingsSkeleton />}>
              {view === "server" ? <ServerView onImport={() => setImportOpen(true)} onExport={downloadSettings} /> : null}
              {view === "sysinfo" ? <SysinfoView /> : null}
              {view === "licenses" ? <LicensesView /> : null}
            </Suspense>
          </div>
        )}
      </div>
      <ImportDialog
        open={importOpen} onOpenChange={setImportOpen}
        onStaged={(count) => {
          toast.success(t("{{count}} imported settings are ready to review", { count }))
          if (view !== "settings") navigate(routeFor("settings", route.query), { replace: true })
          setSettingsMode("unsaved")
        }}
      />
    </div>
  )
}
