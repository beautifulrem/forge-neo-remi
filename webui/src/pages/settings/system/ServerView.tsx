/**
 * Settings → Server and models: version, API documentation and source code
 * links (the old footer; the source: GNU AGPL v3 section 13), reload / restart, model memory (unload, load or load again, the
 * weights in memory, the loaded checkpoint's hash with a CivitAI search link),
 * checkpoint hashes, browser notifications, the settings file and the
 * localization template.
 */
import { useMutation, useQuery } from "@tanstack/react-query"
import { Bell, BookOpen, Code, Download, ExternalLink, FileUp, Fingerprint, HardDriveDownload, Hourglass, ListTree, Loader2, Power, RefreshCw, Upload } from "@/components/icons"
import { type ReactNode, useId, useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { api } from "@/api/endpoints"
import { ROOT } from "@/api/http"
import { useProgress } from "@/api/progress"
import { queryClient } from "@/api/queries"
import { LoadFailed } from "@/components/LoadFailed"
import { useLoadFailure } from "@/api/load-failure"
import { useSession } from "@/api/session"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Progress } from "@/components/ui/progress"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Skeleton } from "@/components/ui/skeleton"
import { requestServerCommand } from "@/features/server-control/server-control"
import { cn } from "@/lib/utils"
import { panelClass, panelTitleClass } from "@/ui/layout/panel"
import { adminErrorMessage } from "../../extensions/extensions-model"
import { downloadLocalizationTemplate } from "../localization-template"
import { hashProgressQuery, loadedModelsQuery, serverStatusQuery } from "../queries"
import { useSettingsEditor } from "../settings-store"

/** An inspector panel (`ui/layout/panel.ts`), not a card: a hairline above, the title on the column's edge. */
function Panel(props: { title: string; description: string; children: ReactNode; aside?: ReactNode; footer?: ReactNode }) {
  const { t } = useTranslation()
  const headingId = useId()
  return (
    <section className={cn("flex flex-col gap-3", panelClass(0))} aria-labelledby={headingId}>
      <div className="flex items-start gap-3">
        <div className="min-w-0 flex-1">
          <h2 id={headingId} className={panelTitleClass(0)}>
            {t(props.title)}
          </h2>
          <p className="text-[0.8rem] text-muted-foreground">{t(props.description)}</p>
        </div>
        {props.aside}
      </div>
      <div className="flex flex-wrap items-center gap-2">{props.children}</div>
      {props.footer}
    </section>
  )
}

function useNotificationPermission() {
  const supported = typeof Notification !== "undefined"
  const [permission, setPermission] = useState<NotificationPermission | "unsupported">(supported ? Notification.permission : "unsupported")
  const request = async () => {
    if (!supported) return
    setPermission(await Notification.requestPermission())
  }
  return { permission, request }
}

/** The weights in memory (the former "List loaded models"), fetched when asked for. */
function LoadedWeights() {
  const { t, i18n } = useTranslation()
  const [shown, setShown] = useState(false)
  const loaded = useQuery({ ...loadedModelsQuery, enabled: shown })
  const failure = useLoadFailure(loaded)
  if (!shown) {
    return (
      <Button variant="ghost" size="sm" className="self-start" onClick={() => setShown(true)}>
        <ListTree aria-hidden />
        {t("Show the weights in memory")}
      </Button>
    )
  }
  return (
    <div className="flex flex-col gap-1.5 rounded-lg bg-muted/50 p-2" aria-live="polite" aria-busy={loaded.isFetching}>
      <div className="flex items-center gap-2 px-1 text-xs font-medium text-muted-foreground">
        <span className="flex-1">{t("Weights in memory")}</span>
        <Button
          variant="ghost"
          size="icon-xs"
          aria-label={t("Refresh")}
          // busy but focusable: the focus stays on it while it loads
          disabled={loaded.isFetching}
          focusableWhenDisabled
          onClick={() => void loaded.refetch()}
          // alone in its row: a 40 px target
          className="relative after:absolute after:-inset-2"
        >
          <RefreshCw className={cn(loaded.isFetching && "animate-spin")} />
        </Button>
      </div>
      {/* a failed refresh keeps the list it had: the error goes above it */}
      {loaded.isError && loaded.data ? (
        <p role="alert" className="px-1 text-xs text-destructive">
          {adminErrorMessage(loaded.error, t)}
        </p>
      ) : null}
      {failure ? (
        <LoadFailed error={failure.error} retrying={failure.retrying} message={adminErrorMessage(failure.error, t)} onRetry={() => void loaded.refetch()} className="px-1 py-0.5 text-xs" />
      ) : !loaded.data ? (
        <Loader2 className="mx-auto size-4 animate-spin text-muted-foreground" aria-label={t("Loading…")} />
      ) : loaded.data.items.length === 0 ? (
        <p className="px-1 text-xs text-muted-foreground">{t("Nothing is loaded.")}</p>
      ) : (
        <table className="w-full text-left text-xs">
          <caption className="sr-only">{t("Weights in memory")}</caption>
          <thead className="text-muted-foreground">
            <tr>
              <th scope="col" className="px-1 py-1 font-medium">
                {t("Model")}
              </th>
              <th scope="col" className="px-1 py-1 text-right font-medium">
                {t("Memory")}
              </th>
              <th scope="col" className="px-1 py-1 text-right font-medium">
                {t("Device")}
              </th>
            </tr>
          </thead>
          <tbody className="tabular-nums">
            {loaded.data.items.map((item, index) => (
              <tr key={`${item.name}-${index}`} className="border-t">
                <td className="px-1 py-1 font-mono">{item.name}</td>
                <td className="px-1 py-1 text-right">{item.memory_mb != null ? t("{{size}} MiB", { size: item.memory_mb.toLocaleString(i18n.language) }) : "—"}</td>
                <td className="px-1 py-1 text-right font-mono">{item.device ?? "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  )
}

/** The loaded checkpoint's SHA256 (short form; full on hover) and a CivitAI search for it, as the old footer linked it. */
function CheckpointHash({ hash }: { hash: string }) {
  const { t } = useTranslation()
  return (
    <p className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground">
      <span>{t("Checkpoint hash")}</span>
      <code className="font-mono text-foreground/85" title={hash}>
        {hash.slice(0, 10)}
      </code>
      <a
        href={`https://civitai.com/search/models?query=${encodeURIComponent(hash)}`}
        target="_blank"
        rel="noopener noreferrer"
        className="inline-flex items-center gap-1 underline-offset-4 hover:text-foreground hover:underline"
      >
        {t("Search on CivitAI")}
        <ExternalLink className="size-3" aria-hidden />
      </a>
    </p>
  )
}

const THREADS = [1, 2, 4, 8, 16]

/** Hash every checkpoint (the former "Calculate hash for all checkpoints"), with progress. */
function CheckpointHashes() {
  const { t } = useTranslation()
  const [threads, setThreads] = useState(1)
  const progress = useQuery(hashProgressQuery)
  const start = useMutation({
    mutationFn: () => api.system.hashCheckpoints(threads),
    onSuccess: (data) => queryClient.setQueryData(hashProgressQuery.queryKey, data),
    onError: (error) => toast.error(t("Could not start hashing"), { description: adminErrorMessage(error, t) }),
  })
  const state = progress.data
  const running = state?.running ?? false
  return (
    <Panel
      title="Checkpoint hashes"
      description="Calculate the hash of every checkpoint that has none yet (used in infotexts and to match models). Large files take a while."
      footer={
        state && (running || state.finished_at) ? (
          <div className="flex flex-col gap-1" aria-live="polite">
            <Progress value={state.total ? (state.done / state.total) * 100 : 100} aria-label={t("Hashing checkpoints")} />
            <p className="text-xs text-muted-foreground tabular-nums">
              {running
                ? t("Hashed {{done}} of {{total}}", { done: state.done, total: state.total })
                : t("Finished: {{count}} checkpoints hashed", { count: state.done - state.failed.length })}
              {state.failed.length > 0 ? ` · ${t("{{label}}: ", { label: t("{{count}} failed", { count: state.failed.length }) })}${state.failed.join(", ")}` : ""}
            </p>
          </div>
        ) : null
      }
    >
      <Select<number> items={THREADS.map((value) => ({ value, label: t("{{count}} at a time", { count: value }) }))} value={threads} onValueChange={(value) => value && setThreads(value)} disabled={running}>
        <SelectTrigger size="sm" aria-label={t("Checkpoints hashed at once")} className="min-w-32">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {THREADS.map((value) => (
            <SelectItem key={value} value={value}>
              {t("{{count}} at a time", { count: value })}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
      <Button variant="outline" size="sm" disabled={running || start.isPending} onClick={() => start.mutate()}>
        {running ? <Hourglass aria-hidden /> : start.isPending ? <Loader2 className="animate-spin" aria-hidden /> : <Fingerprint aria-hidden />}
        {t("Hash all checkpoints")}
      </Button>
    </Panel>
  )
}

export function ServerView({ onImport, onExport }: { onImport: () => void; onExport: (all: boolean) => void }) {
  const { t } = useTranslation()
  const status = useQuery(serverStatusQuery)
  const statusFailure = useLoadFailure(status)
  const source = useSession((s) => s.source)
  const modelLoading = useProgress((s) => s.modelLoading)
  const notifications = useNotificationPermission()
  const model = useMutation({
    mutationFn: (action: "unload" | "load" | "reload") => (action === "unload" ? api.system.unloadModel() : api.system.reloadModel(action === "reload")),
    onSuccess: (_data, action) => toast.success(action === "unload" ? t("The model was unloaded") : t("The model is loaded")),
    // a 422 is a model that failed to load: the server's own toast says why (`model.loaded`)
    onError: (error) => toast.error(t("The model action failed"), { description: adminErrorMessage(error, t, { 422: t("The model could not be loaded.") }) }),
    onSettled: () => {
      void status.refetch()
      void queryClient.invalidateQueries({ queryKey: loadedModelsQuery.queryKey })
    },
  })
  const template = useMutation({
    mutationFn: () => downloadLocalizationTemplate(useSettingsEditor.getState().schema),
    onSuccess: (count) => toast.success(t("Strings downloaded: {{count}}", { count })),
    onError: (error) => toast.error(t("Could not build the template"), { description: adminErrorMessage(error, t) }),
  })
  const restartable = status.data?.restartable ?? false
  const loaded = status.data?.model_loaded
  // before the status arrives (or when its request failed) neither "not available" nor "no model" is known
  const known = status.data !== undefined
  const loadAction = loaded ? "reload" : "load"

  return (
    <div className="mx-auto flex w-full max-w-3xl flex-col gap-5 px-4 py-6 sm:px-6">
      <header>
        <h1 className="font-heading text-xl font-semibold tracking-tight">{t("Server and models")}</h1>
        {/* on a phone each link has a line of its own (a failure and its Retry beside it would wrap the line),
            12 px apart: room for each 20 px link's 32 px target (after:) without reaching the other's */}
        <div className="flex flex-col items-start gap-y-3 text-sm text-muted-foreground sm:flex-row sm:flex-wrap sm:items-center sm:gap-x-3 sm:gap-y-1">
          {/* a failure takes the version's place (-my-1: its Retry does not make the line taller), so the panels stay put */}
          {statusFailure ? (
            <LoadFailed error={statusFailure.error} retrying={statusFailure.retrying} message={t("Could not read the server status")} onRetry={() => void status.refetch()} className="-my-1 py-0" />
          ) : (
            // one line at every width (release, channel, commit and the Forge base can be wider than a phone):
            // a wrapped version would make the line taller than the failure that takes its place
            <span className="min-h-5 max-w-full truncate" title={status.data?.version}>
              {status.data ? t("Version {{version}}", { version: status.data.version }) : " "}
            </span>
          )}
          <a href={`${ROOT}/docs`} target="_blank" rel="noopener noreferrer" className="relative inline-flex items-center gap-1 underline-offset-4 after:absolute after:inset-x-0 after:-inset-y-1.5 hover:text-foreground hover:underline">
            <BookOpen className="size-3.5" aria-hidden />
            {t("API documentation")}
          </a>
          {source ? (
            <a href={source} target="_blank" rel="noopener noreferrer" className="relative inline-flex items-center gap-1 underline-offset-4 after:absolute after:inset-x-0 after:-inset-y-1.5 hover:text-foreground hover:underline">
              <Code className="size-3.5" aria-hidden />
              {t("Source code")}
            </a>
          ) : null}
        </div>
      </header>

      <Panel title="Reload UI" description="Reloads scripts and extensions and rebuilds the app in this process. Use it after enabling, installing or updating extensions, or after editing a script.">
        <Button onClick={() => requestServerCommand("reload")}>
          <RefreshCw aria-hidden />
          {t("Reload UI")}
        </Button>
      </Panel>

      <Panel
        title="Restart server"
        description="Stops the WebUI process and starts it again (needed for settings marked “Requires restart”)."
        aside={known && !restartable ? <Badge variant="outline">{t("Not available")}</Badge> : null}
      >
        <Button variant="outline" onClick={() => requestServerCommand("restart")} disabled={!restartable}>
          <Power aria-hidden />
          {t("Restart server")}
        </Button>
        {known && !restartable ? (
          <p className="text-xs text-muted-foreground">{t("Start the WebUI with webui.sh / webui.bat to restart it from here.")}</p>
        ) : null}
      </Panel>

      <Panel
        title="Model memory"
        description="Unload the model to free RAM and VRAM; load the selected model now instead of at the next generation, or load it again from disk."
        aside={
          // the model's room is the same before and after the status arrives: the description
          // beside it wraps once, not again when a long name replaces the skeleton
          <div className="flex w-[min(14rem,40%)] shrink-0 justify-end">
            {modelLoading || known ? (
              <Badge variant={loaded ? "secondary" : "outline"} className="max-w-full" title={loaded ?? undefined}>
                {/* the badge is a centring flex box: only a text box of its own ends a long name in an ellipsis */}
                <span className="min-w-0 truncate">{modelLoading ? t("Loading…") : loaded ? loaded.replace(/\s*\[[0-9a-f]{6,}\]$/i, "") : t("No model loaded")}</span>
              </Badge>
            ) : status.isPending ? (
              <Skeleton className="h-5 w-28 max-w-full" />
            ) : (
              // the status failed: which model is loaded is not known
              <Badge variant="outline" className="text-muted-foreground">
                {t("Unknown")}
              </Badge>
            )}
          </div>
        }
        footer={
          <>
            {/* the hash line's room while the status loads (a model is usually loaded): then the panels below do not jump */}
            {status.isPending ? <Skeleton className="h-4 w-56" /> : loaded && status.data?.model_hash ? <CheckpointHash hash={status.data.model_hash} /> : null}
            <LoadedWeights />
          </>
        }
      >
        <Button variant="outline" disabled={model.isPending || !loaded} onClick={() => model.mutate("unload")}>
          {model.isPending && model.variables === "unload" ? <Loader2 className="animate-spin" aria-hidden /> : <HardDriveDownload aria-hidden />}
          {t("Unload model")}
        </Button>
        <Button variant="outline" disabled={model.isPending || modelLoading !== null || !known} onClick={() => model.mutate(loadAction)}>
          {/* a load lasts until the model is in memory, often minutes: a still mark */}
          {model.isPending && model.variables !== "unload" ? <Hourglass aria-hidden /> : <Upload aria-hidden />}
          {loaded ? t("Reload model from disk") : t("Load model")}
        </Button>
      </Panel>

      <CheckpointHashes />

      <Panel
        title="Browser notifications"
        description="Notify when a job finishes while this tab is in the background."
        aside={
          <Badge variant={notifications.permission === "granted" ? "secondary" : "outline"}>
            {notifications.permission === "granted"
              ? t("Allowed")
              : notifications.permission === "denied"
                ? t("Blocked")
                : notifications.permission === "unsupported"
                  ? t("Not supported")
                  : t("Not asked yet")}
          </Badge>
        }
      >
        <Button variant="outline" disabled={notifications.permission !== "default"} onClick={() => void notifications.request()}>
          <Bell aria-hidden />
          {t("Allow notifications")}
        </Button>
        {notifications.permission === "denied" ? <p className="text-xs text-muted-foreground">{t("Allow them in the browser's site settings.")}</p> : null}
      </Panel>

      <Panel title="Settings file" description="Back up your settings as a JSON file, or bring settings over from another installation.">
        <Button variant="outline" onClick={() => onExport(false)}>
          <Download aria-hidden />
          {t("Export changed settings")}
        </Button>
        <Button variant="ghost" onClick={() => onExport(true)}>
          {t("Export all settings")}
        </Button>
        <Button variant="outline" onClick={onImport} className="sm:ml-auto">
          <FileUp aria-hidden />
          {t("Import settings…")}
        </Button>
      </Panel>

      <Panel
        title="Localization template"
        description="Every English string of the UI as JSON, with the current language's translations filled in: a start for a new localizations/<language>.json."
      >
        <Button variant="outline" disabled={template.isPending} onClick={() => template.mutate()}>
          {template.isPending ? <Loader2 className="animate-spin" aria-hidden /> : <Download aria-hidden />}
          {t("Download localization template")}
        </Button>
      </Panel>
    </div>
  )
}
