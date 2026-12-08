/** Installed extensions tab: stage enable/update switches, check updates, uninstall, apply & reload. */
import { useQuery } from "@tanstack/react-query"
import { ArrowUpCircle, Check, ChevronDown, CircleAlert, Ellipsis, ExternalLink, GitBranch, Loader2, RefreshCw, Trash2, X } from "@/components/icons"
import { type ReactNode, useEffect, useId, useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { create } from "zustand"
import { api } from "@/api/endpoints"
import { useLoadFailure } from "@/api/load-failure"
import { queryClient } from "@/api/queries"
import { useRouteParams, useRouteSearch } from "@/app/route-params"
import { ConfirmDialogView } from "@/components/ConfirmDialogView"
import { LoadFailed, SkeletonRows } from "@/components/LoadFailed"
import { SearchInput } from "@/components/SearchInput"
import { Segmented } from "@/components/Segmented"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Checkbox } from "@/components/ui/checkbox"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuSeparator, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { Progress } from "@/components/ui/progress"
import { Switch } from "@/components/ui/switch"
import { requestServerCommand, runServerCommandAfterApply } from "@/features/server-control/server-control"
import { useUnsaved } from "@/features/server-control/unsaved"
import { useActionMutation } from "@/lib/use-action-mutation"
import { usePinnedBar } from "@/lib/use-pinned-bar"
import { cn } from "@/lib/utils"
import { panelClass, panelTitleClass } from "@/ui/layout/panel"
import { webUrl } from "@/ui/rich-text"
import {
  adminErrorMessage, checkForUpdates, disabledList, extensionKeys, type ExtensionInfo, formatDate, installedQuery, isEnabled, NO_CHANGES,
  pruneStaged, putExtension, stageEnabled, stagedCount, stageUpdate, type Staged, stopUpdateCheck, useUpdateCheck,
} from "./extensions-model"

const useStaged = create<{ staged: Staged; set: (staged: Staged) => void }>()((set) => ({ staged: NO_CHANGES, set: (staged) => set({ staged }) }))
const DISABLE_ALL = [{ value: "none", label: "None" }, { value: "extra", label: "Extra" }, { value: "all", label: "All" }] as const
const INSTALLED_PARAMS = { q: "" }

function StatusBadge({ ext, checking }: { ext: ExtensionInfo; checking: boolean }) {
  const { t } = useTranslation()
  if (checking) return <Badge variant="outline" className="gap-1"><Loader2 className="animate-spin" aria-hidden />{t("Checking…")}</Badge>
  if (ext.can_update) return <Badge variant="secondary" className="gap-1"><ArrowUpCircle className="text-primary" aria-hidden />{t(ext.status === "behind HEAD" ? "Behind HEAD" : "Update available")}</Badge>
  if (ext.status === "latest") return <Badge variant="secondary" className="gap-1"><Check aria-hidden />{t("Up to date")}</Badge>
  if (ext.status?.startsWith("unknown (")) return <Badge variant="destructive" className="gap-1"><CircleAlert aria-hidden />{t("Check failed")}</Badge>
  return null
}

function ExtensionRow({ ext, staged, access, checking, onUninstall }: { ext: ExtensionInfo; staged: Staged; access: boolean; checking: boolean; onUninstall: (ext: ExtensionInfo) => void }) {
  const { t, i18n } = useTranslation()
  const set = useStaged((s) => s.set)
  const enabled = isEnabled(ext, staged)
  const changed = Object.hasOwn(staged.enabled, ext.name)
  const marked = staged.update.includes(ext.name)
  const check = useActionMutation({
    mutationFn: () => api.extensions.check(ext.name),
    onSuccess: putExtension,
    error: t("Could not check {{name}}", { name: ext.name }),
    formatError: (err) => adminErrorMessage(err, t),
  })
  const switchId = useId()
  const remoteWeb = webUrl(ext.remote_url)
  const commitWeb = webUrl(ext.commit_url)

  return (
    <li className={cn("flex flex-wrap items-center gap-x-3 gap-y-1.5 rounded-lg px-3 py-2.5 transition-colors hover:bg-muted/40", changed && "bg-primary/[0.06]")}>
      <Switch id={switchId} checked={enabled} disabled={!access} onCheckedChange={(on) => set(stageEnabled(staged, ext, on))} aria-describedby={`${switchId}-meta`} />
      <div className="min-w-0 flex-1 basis-48">
        <label htmlFor={switchId} title={ext.name} className={cn("block truncate text-sm font-medium", !enabled && "text-muted-foreground line-through decoration-muted-foreground/50")}>{ext.name}</label>
        <p id={`${switchId}-meta`} className="flex flex-wrap items-center gap-x-2 text-xs text-muted-foreground">
          {remoteWeb ? (
            <a href={remoteWeb} title={ext.remote_url ?? undefined} target="_blank" rel="noreferrer noopener" className="inline-flex max-w-72 min-w-0 items-center gap-0.5 hover:text-foreground hover:underline">
              <span className="truncate">{ext.remote_url!.replace(/^https:\/\/(www\.)?/, "")}</span>
              <ExternalLink className="size-3 shrink-0" aria-hidden />
            </a>
          ) : ext.remote_url ? (
            <span title={ext.remote_url} className="max-w-72 min-w-0 truncate font-mono">{ext.remote_url}</span>
          ) : (
            <span>{ext.builtin ? t("Built-in") : t("Local folder")}</span>
          )}
          {ext.branch ? <span className="inline-flex items-center gap-0.5"><GitBranch className="size-3" aria-hidden />{ext.branch}</span> : null}
          {ext.version ? (commitWeb ? <a href={commitWeb} target="_blank" rel="noreferrer noopener" className="font-mono hover:text-foreground hover:underline">{ext.version}</a> : <span className="font-mono">{ext.version}</span>) : null}
          {ext.commit_date ? <span className="tabular-nums">{formatDate(ext.commit_date, i18n.language)}</span> : null}
          {changed ? <span className="font-medium text-primary">{enabled ? t("Will be enabled") : t("Will be disabled")}</span> : null}
        </p>
      </div>
      <StatusBadge ext={ext} checking={checking || check.isPending} />
      {ext.can_update ? (
        <label className="flex items-center gap-1.5 text-xs">
          <Checkbox checked={marked} disabled={!access} onCheckedChange={(on) => set(stageUpdate(staged, ext.name, Boolean(on)))} />
          {t("Update")}
        </label>
      ) : null}
      <DropdownMenu>
        <DropdownMenuTrigger render={<Button variant="ghost" size="icon-sm" aria-label={t("Actions for {{name}}", { name: ext.name })} />}><Ellipsis /></DropdownMenuTrigger>
        <DropdownMenuContent align="end" className="w-52">
          <DropdownMenuItem disabled={!access || !ext.remote || check.isPending} onClick={() => check.mutate()}><RefreshCw aria-hidden />{t("Check for updates")}</DropdownMenuItem>
          {remoteWeb ? <DropdownMenuItem render={<a href={remoteWeb} target="_blank" rel="noreferrer noopener" />}><ExternalLink aria-hidden />{t("Open repository")}</DropdownMenuItem> : null}
          {!ext.builtin ? (
            <>
              <DropdownMenuSeparator />
              <DropdownMenuItem variant="destructive" disabled={!access} onClick={() => onUninstall(ext)}><Trash2 aria-hidden />{t("Uninstall…")}</DropdownMenuItem>
            </>
          ) : null}
        </DropdownMenuContent>
      </DropdownMenu>
    </li>
  )
}

function Group({ title, count, defaultOpen, filtering, children }: { title: string; count: number; defaultOpen: boolean; filtering: boolean; children: ReactNode }) {
  const { t } = useTranslation()
  const [open, setOpen] = useState(defaultOpen || filtering)
  const [wasFiltering, setWasFiltering] = useState(filtering)
  if (wasFiltering !== filtering) {
    setWasFiltering(filtering)
    if (filtering && count > 0) setOpen(true)
  }
  return (
    <Collapsible open={open} onOpenChange={setOpen} className={panelClass(0)}>
      <CollapsibleTrigger className={cn("flex min-h-8 w-full items-center gap-2 rounded-sm text-left outline-none focus-visible:ring-3 focus-visible:ring-focus-ring", panelTitleClass(0))}>
        {t(title)}
        <span className="text-xs font-normal text-muted-foreground tabular-nums">{count}</span>
        <ChevronDown className={cn("ml-auto size-4 text-muted-foreground transition-transform duration-150", !open && "-rotate-90")} aria-hidden />
      </CollapsibleTrigger>
      <CollapsibleContent><ul className="-mx-3 flex flex-col pt-1">{children}</ul></CollapsibleContent>
    </Collapsible>
  )
}

export function InstalledView() {
  const { t } = useTranslation()
  const list = useQuery(installedQuery)
  const failure = useLoadFailure(list)
  const staged = useStaged((s) => s.staged)
  const setStaged = useStaged((s) => s.set)
  const progress = useUpdateCheck((s) => s.progress)
  const [params, setParams] = useRouteParams(INSTALLED_PARAMS)
  const [query, setQuery] = useRouteSearch(params.q, (q) => setParams({ q }))
  const [uninstalling, setUninstalling] = useState<ExtensionInfo | null>(null)
  const items = list.data?.items ?? []
  const access = list.data?.access ?? false
  const count = stagedCount(staged)
  const pendingBarRef = usePinnedBar("bottom")
  const setUnsaved = useUnsaved((s) => s.set)
  useEffect(() => setUnsaved("extensions", count), [count, setUnsaved])

  useEffect(() => {
    if (!list.data) return
    const cur = useStaged.getState().staged
    const pruned = pruneStaged(cur, list.data.items)
    if (stagedCount(pruned) !== stagedCount(cur)) setStaged(pruned)
  }, [list.data, setStaged])

  const formatErr = (err: unknown) => adminErrorMessage(err, t)
  const disableAll = useActionMutation({
    mutationFn: (value: "none" | "extra" | "all") => api.extensions.configure({ disable_all: value }),
    onSuccess: (data) => {
      queryClient.setQueryData(extensionKeys.installed, data)
      toast.success(t("Saved. Reload the UI to apply it."), { action: { label: t("Reload UI"), onClick: () => requestServerCommand("reload") } })
    },
    error: t("Could not save"),
    formatError: formatErr,
  })

  const apply = useActionMutation({
    mutationFn: async (reload: boolean) => {
      const disabled = disabledList(items, staged)
      if (disabled) queryClient.setQueryData(extensionKeys.installed, await api.extensions.configure({ disabled }))
      if (staged.update.length) queryClient.setQueryData(extensionKeys.installed, await api.extensions.update(staged.update))
      return reload
    },
    onSuccess: (reload) => {
      setStaged(NO_CHANGES)
      setUnsaved("extensions", 0)
      if (reload) runServerCommandAfterApply("reload")
    },
    success: (reload) => (reload ? undefined : t("Saved. The changes load with the next Reload UI.")),
    error: t("The changes were not applied"),
    formatError: formatErr,
    onError: () => void queryClient.invalidateQueries({ queryKey: extensionKeys.installed }),
  })

  const uninstall = useActionMutation({
    mutationFn: (name: string) => api.extensions.uninstall(name),
    onSuccess: (_d, name) => {
      toast.success(t("{{name}} was uninstalled", { name }), {
        description: t("Reload the UI to unload its scripts."),
        action: { label: t("Reload UI"), onClick: () => requestServerCommand("reload") },
      })
      setUninstalling(null)
    },
    error: t("Could not uninstall"),
    formatError: formatErr,
    onSettled: () => void queryClient.invalidateQueries({ queryKey: ["extensions"] }),
  })

  const check = async () => {
    const res = await checkForUpdates(items)
    if (res.busy) return
    if (!res.total) toast.info(t("No user extensions to check"), { description: t("Only enabled extensions installed from a Git repository are checked; built-in ones update with the WebUI.") })
    else if (res.failed.length) toast.warning(t("{{count}} extensions could not be checked", { count: res.failed.length }), { description: res.failed.join(", ") })
    else if (!res.cancelled && res.checked > 0) toast.success(res.available > 0 ? t("{{count}} updates available", { count: res.available }) : t("Everything is up to date"))
  }

  if (failure) return <LoadFailed error={failure.error} retrying={failure.retrying} message={adminErrorMessage(failure.error, t)} onRetry={() => void list.refetch()} />
  if (list.isPending) return <SkeletonRows count={6} />

  const terms = query.toLowerCase().split(/\s+/).filter(Boolean)
  const visible = terms.length ? items.filter((e) => terms.every((term) => `${e.name} ${e.remote ?? ""}`.toLowerCase().includes(term))) : items
  const user = visible.filter((e) => !e.builtin)
  const builtin = visible.filter((e) => e.builtin)
  const checking = new Set(progress?.current ?? [])
  const updatable = items.filter((e) => e.can_update).map((e) => e.name)
  const row = (ext: ExtensionInfo) => <ExtensionRow key={ext.name} ext={ext} staged={staged} access={access} checking={checking.has(ext.name)} onUninstall={setUninstalling} />

  return (
    <div className="flex flex-col gap-4 pb-20">
      {list.data?.disabled_by ? (
        <p role="status" className="flex items-start gap-2 rounded-lg bg-warning/10 px-3 py-2 text-sm">
          <CircleAlert className="mt-0.5 size-4 shrink-0 text-warning" aria-hidden />
          {list.data.disabled_by.startsWith("--")
            ? t("Extensions are not loaded because the server was started with {{flag}}.", { flag: list.data.disabled_by })
            : list.data.disabled_by === "all"
              ? t("“Disable all extensions” is set to All: no extension is loaded.")
              : t("“Disable all extensions” is set to Extra: only built-in extensions are loaded.")}
        </p>
      ) : null}

      <div className="flex flex-wrap items-center gap-2">
        <SearchInput value={query} onValueChange={setQuery} placeholder={t("Filter extensions")} aria-label={t("Filter extensions")} wrapperClassName="min-w-44 flex-1 sm:max-w-xs" className="text-base md:text-sm" />
        <div className="flex items-center gap-2">
          <span id="disable-all-label" className="text-xs text-muted-foreground">{t("Disable all extensions")}</span>
          <Segmented
            size="sm" aria-labelledby="disable-all-label" options={DISABLE_ALL.map((o) => ({ value: o.value, label: t(o.label) }))}
            value={(disableAll.isPending ? disableAll.variables : list.data?.disable_all) as "none" | "extra" | "all"}
            onValueChange={(v) => disableAll.mutate(v)} disabled={!access || disableAll.isPending}
          />
        </div>
        <div className="ml-auto flex items-center gap-2">
          {updatable.length > 0 ? (
            <Button variant="ghost" size="sm" disabled={!access} onClick={() => setStaged({ ...staged, update: staged.update.length === updatable.length ? [] : updatable })}>
              {staged.update.length === updatable.length ? t("Unmark updates") : t("Mark all updates")}
            </Button>
          ) : null}
          {progress ? (
            <Button variant="outline" size="sm" onClick={stopUpdateCheck}><X aria-hidden />{t("Stop")}</Button>
          ) : (
            <Button variant="outline" size="sm" disabled={!access} onClick={() => void check()}><RefreshCw aria-hidden />{t("Check for updates")}</Button>
          )}
        </div>
      </div>

      {progress ? (
        <Progress value={progress.total ? (progress.done / progress.total) * 100 : 0} aria-label={t("Checking for updates")} className="gap-1.5">
          <span className="w-full text-xs text-muted-foreground tabular-nums">
            {t("Checked {{done}} of {{total}}", { done: progress.done, total: progress.total })}
            {progress.current.length ? ` · ${progress.current.join(", ")}` : ""}
          </span>
        </Progress>
      ) : null}

      <Group title="Installed" count={user.length} defaultOpen filtering={terms.length > 0}>
        {user.length ? user.map(row) : terms.length ? (
          <li className="flex flex-wrap items-center gap-x-3 gap-y-2 px-3 py-4 text-sm text-muted-foreground">
            {t("No extension matches.")}
            <Button variant="outline" size="sm" onClick={() => { setQuery(""); setParams({ q: "" }) }}>{t("Clear filters")}</Button>
          </li>
        ) : (
          <li className="px-3 py-4 text-sm text-muted-foreground">{t("No extensions installed yet. Find some under Available.")}</li>
        )}
      </Group>
      <Group title="Built-in" count={builtin.length} defaultOpen={false} filtering={terms.length > 0}>{builtin.map(row)}</Group>

      {count > 0 ? (
        <div ref={pendingBarRef} role="region" aria-label={t("Pending extension changes")} className="sticky bottom-3 z-10 flex justify-center md:bottom-[max(0.75rem,calc(env(safe-area-inset-bottom)+0.5rem))]">
          <div data-toast-obstacle data-slot="floating-bar" className="flex w-full max-w-2xl flex-wrap items-center gap-2 rounded-md bg-popover px-3 py-2 shadow-lg animate-in fade-in slide-in-from-bottom-2">
            <p className="min-w-0 flex-1 text-sm" aria-live="polite">
              {t("{{toggles}} switched, {{updates}} to update", { toggles: Object.keys(staged.enabled).length, updates: staged.update.length })}
            </p>
            <Button variant="ghost" size="sm" disabled={apply.isPending} onClick={() => setStaged(NO_CHANGES)}>{t("Discard")}</Button>
            <Button variant="outline" size="sm" disabled={apply.isPending} onClick={() => apply.mutate(false)}>{t("Save")}</Button>
            <Button size="sm" disabled={apply.isPending} onClick={() => apply.mutate(true)}>
              {apply.isPending ? <Loader2 className="animate-spin" aria-hidden /> : null}{t("Apply and reload UI")}
            </Button>
          </div>
        </div>
      ) : null}
      <ConfirmDialogView
        open={uninstalling !== null} onOpenChange={(o) => !o && setUninstalling(null)}
        title={t("Uninstall {{name}}?", { name: uninstalling?.name ?? "" })}
        description={t("Its folder is deleted, with any files it keeps there. This cannot be undone.")}
        confirmLabel={t("Uninstall")} destructive pending={uninstall.isPending}
        onConfirm={() => uninstalling && uninstall.mutate(uninstalling.name)}
      />
    </div>
  )
}
