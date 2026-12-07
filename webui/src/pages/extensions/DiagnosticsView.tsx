/** Extensions Health Diagnostics & Worker / Multi-GPU / MLX Monitor view (`#/extensions?tab=diagnostics`). */
import { queryOptions, useMutation, useQuery } from "@tanstack/react-query"
import { RefreshCw, RotateCw } from "@/components/icons"
import type { ReactNode } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { api } from "@/api/endpoints"
import { ApiError } from "@/api/http"
import { useLoadFailure } from "@/api/load-failure"
import { keys, queryClient, workersQuery } from "@/api/queries"
import type { ExtensionDiagnosticItem, WorkersResponse } from "@/api/types"
import { useRouteParams, useRouteSearch } from "@/app/route-params"
import { LoadFailed, SkeletonRows } from "@/components/LoadFailed"
import { SearchInput } from "@/components/SearchInput"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { PRESSED_TINT_CLASS } from "@/components/ui/toggle"
import { errorText, serverText } from "@/features/errors/error-text"
import { formatMemMb, WORKER_STATE_LABELS } from "@/features/model-bar/model-badges"
import { i18n } from "@/i18n"
import { cn } from "@/lib/utils"
import { panelClass, panelTitleClass } from "@/ui/layout/panel"
import { sentenceText } from "@/ui/messages"

type DiagFilter = "all" | "issues" | "manifest" | "disabled"
const DIAGNOSTICS_KEY = ["extensions", "diagnostics"] as const
const extensionDiagnosticsQuery = queryOptions({ queryKey: DIAGNOSTICS_KEY, queryFn: ({ signal }) => api.extensions.diagnostics(signal), staleTime: 15_000, retry: false })
const DIAGNOSTICS_PARAMS = { q: "", filter: "all" }
const DIAG_FILTERS: readonly { id: DiagFilter; label: string }[] = [
  { id: "all", label: "All" },
  { id: "issues", label: "Issues only" },
  { id: "manifest", label: "Manifest only" },
  { id: "disabled", label: "Disabled" },
]
const MODE_LABELS: Record<string, string> = { pool: "Multi-GPU pool", subprocess: "Subprocess worker", inprocess: "In-process" }
const HEALTH_META: Record<string, { dot: string; text: string; label: string }> = {
  healthy: { dot: "bg-success", text: "text-foreground", label: "Healthy" },
  degraded: { dot: "bg-warning", text: "text-advice-warn", label: "Degraded" },
  error: { dot: "bg-destructive", text: "text-destructive", label: "Error" },
  disabled: { dot: "bg-muted-foreground/50", text: "text-muted-foreground", label: "Disabled" },
}

const formatMb = (mb: number | null | undefined) => formatMemMb(mb) ?? "—"
const refreshDiagnostics = () => {
  void queryClient.invalidateQueries({ queryKey: DIAGNOSTICS_KEY })
  void queryClient.invalidateQueries({ queryKey: keys.workers })
}
const workerDot = (state: string) => {
  const s = state.toLowerCase()
  return s === "idle" || s === "ready" || s === "running" ? "bg-success" : s === "error" || s === "crashed" || s === "dead" || s === "stopped" ? "bg-destructive" : "bg-warning"
}
function manifestReason(item: ExtensionDiagnosticItem, language: string): string {
  const details = item.manifest_error_details ?? (item.manifest_errors ?? []).map((message) => ({ message }))
  return details.map((d) => sentenceText(i18n, d.message, d.template, d.params, language)).join(" · ")
}

const Sep = () => <span className="text-muted-foreground/45 select-none" aria-hidden>·</span>
function StatusDot({ dot, className, children }: { dot: string; className?: string; children: ReactNode }) {
  return (
    <span className={cn("inline-flex items-center gap-1.5", className)}>
      <span className={cn("size-1.5 shrink-0 rounded-full", dot)} aria-hidden />
      {children}
    </span>
  )
}
function Kv({ label, children, className, title }: { label: string; children: ReactNode; className?: string; title?: string }) {
  const { t } = useTranslation()
  return <span className={className} title={title}>{t("{{label}}: ", { label })}{children}</span>
}

export function DiagnosticsView() {
  const { t, i18n: { language } } = useTranslation()
  const [params, setParams] = useRouteParams(DIAGNOSTICS_PARAMS)
  const [search, setSearch] = useRouteSearch(params.q, (q) => setParams({ q }))
  const filter = (DIAG_FILTERS.some((f) => f.id === params.filter) ? params.filter : "all") as DiagFilter

  const diag = useQuery(extensionDiagnosticsQuery)
  const failure = useLoadFailure(diag)
  const workers = useQuery(workersQuery)
  const restart = useMutation({
    mutationFn: (workerId: string) => api.workers.restart(workerId),
    onSuccess: (res) => {
      refreshDiagnostics()
      toast.success(t("Worker restarted"), res.note ? { description: serverText(res.note, language) } : undefined)
    },
    onError: (err) => toast.error(t("Could not restart worker"), { description: errorText(err) }),
  })

  const terms = search.trim().toLowerCase().split(/\s+/).filter(Boolean)
  const items = (diag.data?.items ?? []).filter((item) => {
    if (filter === "issues" && item.health !== "degraded" && item.health !== "error" && !item.hook_warnings && !item.hook_errors && !item.action_errors) return false
    if (filter === "manifest" && item.manifest_status === "missing") return false
    if (filter === "disabled" && item.enabled && item.health !== "disabled") return false
    if (!terms.length) return true
    const scriptsText = (item.disabled_scripts ?? []).map((s) => [s.title, s.id, s.kind, s.tab, s.reason].filter(Boolean).join(" ")).join(" ")
    const errorsText = (item.recent_errors ?? []).map((entry) => `${entry.kind} ${entry.message}`).join(" ")
    const hay = `${item.name} ${item.last_error ?? ""} ${scriptsText} ${errorsText} ${item.manifest?.requires_capabilities?.join(" ") ?? ""}`.toLowerCase()
    return terms.every((term) => hay.includes(term))
  })
  const modeKey = (mode: WorkersResponse["mode"]) => MODE_LABELS[mode] ?? "In-process"

  return (
    <div className="flex flex-col gap-5 pb-12">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground tabular-nums">
          {diag.data ? <Kv label={t("Remi API version")} className="font-mono text-foreground">{diag.data.api_version}</Kv> : null}
          {diag.data && workers.data ? <Sep /> : null}
          {workers.data ? <Kv label={t("Worker mode")}><span className="font-medium text-foreground">{t(modeKey(workers.data.mode))}</span></Kv> : null}
          {diag.data?.summary ? (
            <>
              <Sep /><StatusDot dot="bg-success">{diag.data.summary.healthy} {t("Healthy")}</StatusDot>
              {diag.data.summary.degraded > 0 ? <><Sep /><StatusDot dot="bg-warning" className="text-advice-warn">{diag.data.summary.degraded} {t("Degraded")}</StatusDot></> : null}
              {diag.data.summary.error > 0 ? <><Sep /><StatusDot dot="bg-destructive" className="text-destructive">{diag.data.summary.error} {t("Error")}</StatusDot></> : null}
              <Sep /><span className="font-mono">{diag.data.summary.with_manifest}/{diag.data.summary.total} {t("With manifest")}</span>
            </>
          ) : null}
        </div>
        <Button variant="ghost" size="sm" className="h-7 gap-1.5 px-2 text-xs text-muted-foreground hover:text-foreground" onClick={refreshDiagnostics}>
          <RefreshCw className="size-3.5" aria-hidden />{t("Refresh diagnostics")}
        </Button>
      </div>

      <section className={cn("flex flex-col gap-1", panelClass(0))} aria-label={t("Runtime & workers")}>
        <div className="flex min-h-8 items-center justify-between gap-2"><h2 className={panelTitleClass(0)}>{t("Runtime & workers")}</h2></div>
        {workers.data?.note ? <p className="pb-1 text-xs text-muted-foreground">{serverText(workers.data.note, language)}</p> : null}
        {workers.isPending ? (
          <div className="py-2"><Skeleton className="h-20 w-full" /></div>
        ) : workers.isError && !workers.data ? (
          <p className="py-2 text-sm text-muted-foreground">{t("Workers status unavailable on this server.")}</p>
        ) : (
          <div className="divide-y divide-border/70">
            {!workers.data?.workers?.length ? (
              <p className="py-2 text-sm text-muted-foreground">{t("No workers reported")}</p>
            ) : (
              workers.data.workers.map((w) => {
                const usedMb = w.vram_total_mb != null && w.vram_free_mb != null ? Math.max(0, w.vram_total_mb - w.vram_free_mb) : null
                const usedPct = usedMb != null && w.vram_total_mb ? Math.min(100, (usedMb / w.vram_total_mb) * 100) : null
                const isInProc = workers.data.mode === "inprocess" || w.backend === "inprocess"
                const stateKey = WORKER_STATE_LABELS[w.state.toLowerCase()]
                return (
                  <div key={w.worker_id} className="flex flex-col gap-2.5 py-3">
                    <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1.5">
                      <span className="font-mono text-sm font-semibold text-foreground">{w.worker_id}</span>
                      <Sep /><span className="font-mono text-xs text-muted-foreground">{w.backend} · {w.device}</span>
                      <Sep /><StatusDot dot={workerDot(w.state)} className="text-xs font-medium text-foreground"><span>{stateKey ? t(stateKey) : w.state}</span></StatusDot>
                      <Button
                        variant="outline" size="sm" className="ml-auto h-7 gap-1.5 px-2.5 text-xs"
                        disabled={restart.isPending || isInProc}
                        title={isInProc ? (workers.data.note ? serverText(workers.data.note, language) : t("In-process")) : undefined}
                        onClick={() => restart.mutate(w.worker_id)}
                      >
                        <RotateCw className="size-3" aria-hidden />{t("Restart worker")}
                      </Button>
                    </div>
                    <div className="flex flex-col gap-1.5">
                      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground tabular-nums">
                        {w.gpu_name ? <span className="text-foreground/90">{w.gpu_name}</span> : null}
                        {w.pid ? <span className="font-mono">PID {w.pid}</span> : null}
                        {w.loaded_model ? <Kv label={t("Loaded model")} className="min-w-0 truncate" title={w.loaded_model}><span className="font-mono text-foreground">{w.loaded_model}</span></Kv> : null}
                        {w.current_job_id ? <Kv label={t("Running")} className="min-w-0 truncate" title={w.current_job_id}><span className="font-mono text-foreground">{w.current_job_id}</span></Kv> : null}
                        <Kv label={t("Jobs completed")}><span className="font-mono text-foreground">{w.jobs_completed}</span></Kv>
                        <Kv label={t("Failed")}><span className={cn("font-mono", w.jobs_failed > 0 ? "text-destructive" : "text-foreground")}>{w.jobs_failed}</span></Kv>
                        <Kv label={t("Restarts")}><span className="font-mono text-foreground">{w.restarts}</span></Kv>
                        {usedMb != null && w.vram_total_mb != null ? <Kv label={t("VRAM")} className="font-mono text-foreground sm:ml-auto">{formatMb(usedMb)} / {formatMb(w.vram_total_mb)}</Kv> : null}
                      </div>
                      {usedPct != null ? (
                        <div role="progressbar" aria-label={t("VRAM")} aria-valuenow={Math.round(usedPct)} aria-valuemin={0} aria-valuemax={100} className="h-0.5 w-full overflow-hidden rounded-full bg-[var(--slider-groove)]">
                          <div className="h-full w-full origin-left rounded-full bg-foreground/70 transition-transform duration-200" style={{ transform: `scaleX(${usedPct / 100})` }} />
                        </div>
                      ) : null}
                    </div>
                    {w.quant_formats?.length ? <p className="font-mono text-[0.6875rem] text-muted-foreground">{w.quant_formats.join(" · ")}</p> : null}
                  </div>
                )
              })
            )}
            {workers.data.mlx ? (
              <div className="flex flex-wrap items-center justify-between gap-2 py-2.5 text-xs">
                <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
                  <span className="font-medium text-foreground">{t("Apple Silicon MLX sidecar")}</span>
                  <Sep />
                  <StatusDot dot={workers.data.mlx.available ? "bg-success" : "bg-muted-foreground/50"} className={cn("font-medium", workers.data.mlx.available ? "text-success" : "text-muted-foreground")}>
                    {workers.data.mlx.available ? t("MLX available") : t("MLX unavailable")}
                  </StatusDot>
                  {workers.data.mlx.unified_memory_mb ? <><Sep /><Kv label={t("Unified memory")} className="font-mono text-muted-foreground tabular-nums">{formatMb(workers.data.mlx.unified_memory_mb)}</Kv></> : null}
                  {workers.data.mlx.mlx_version ? <><Sep /><span className="font-mono text-muted-foreground">mlx {workers.data.mlx.mlx_version}</span></> : null}
                </div>
                {workers.data.mlx.reason ? <span className="text-muted-foreground">{serverText(workers.data.mlx.reason, language)}</span> : null}
              </div>
            ) : null}
          </div>
        )}
      </section>

      <section className={cn("flex flex-col gap-1", panelClass(0))} aria-label={t("Extension health & API")}>
        <div className="flex min-h-8 flex-wrap items-center gap-2">
          <h2 className={cn("mr-2", panelTitleClass(0))}>{t("Extension health & API")}</h2>
          <div className="flex flex-wrap items-center gap-0.5" role="group" aria-label={t("Filter diagnostics…")}>
            {DIAG_FILTERS.map((btn) => (
              <button
                key={btn.id} type="button" aria-pressed={filter === btn.id} onClick={() => setParams({ filter: btn.id })}
                className={cn("relative h-7 rounded-sm px-2 text-xs font-medium transition-colors outline-none focus-visible:ring-3 focus-visible:ring-focus-ring text-muted-foreground hover:bg-muted/50 hover:text-foreground", PRESSED_TINT_CLASS)}
              >
                {t(btn.label)}
              </button>
            ))}
          </div>
          <SearchInput value={search} onValueChange={setSearch} placeholder={t("Filter diagnostics…")} aria-label={t("Filter diagnostics…")} wrapperClassName="ml-auto min-w-44 flex-1 sm:max-w-56 sm:flex-initial" />
        </div>

        {failure && failure.error instanceof ApiError && failure.error.status === 404 ? (
          <p className="py-2 text-sm text-muted-foreground">{t("Diagnostics unavailable on this server.")}</p>
        ) : failure ? (
          <LoadFailed error={failure.error} retrying={failure.retrying} onRetry={() => void diag.refetch()} className="py-2" />
        ) : diag.isPending ? (
          <SkeletonRows count={4} rowClassName="h-10 w-full" className="py-2" />
        ) : !items.length ? (
          <p className="py-8 text-center text-sm text-muted-foreground">{t("No extension diagnostics match.")}</p>
        ) : (
          <ul className="divide-y divide-border/70">
            {items.map((item) => {
              const totalErrors = (item.hook_errors ?? 0) + (item.action_errors ?? 0) + (item.action_timeouts ?? 0)
              const disabledScripts = (item.disabled_scripts ?? [])
                .map((s) => {
                  const name = s.title || s.id || s.kind || ""
                  const scope = s.tab ? `${name} (${s.tab})` : name
                  return scope && s.reason ? `${t("{{label}}: ", { label: scope })}${s.reason}` : s.reason || scope
                })
                .filter(Boolean)
                .join("; ")
              const recentErrors = item.recent_errors ?? []
              const showLastError = Boolean(item.last_error) && !recentErrors.some((entry) => entry.message === item.last_error)
              const badManifest = item.manifest_status === "incompatible" || item.manifest_status === "invalid"
              const caps = item.manifest?.requires_capabilities ?? []
              const reason = manifestReason(item, language)
              const h = HEALTH_META[item.health] ?? HEALTH_META.disabled!

              return (
                <li key={item.name} className="py-2.5">
                  <div className="grid grid-cols-1 items-center gap-x-3 gap-y-1 md:grid-cols-[minmax(12rem,1.4fr)_6.25rem_5.25rem_5.5rem_minmax(0,1fr)_11rem]">
                    <span className="truncate font-mono text-[0.8rem] font-medium text-foreground" title={item.name}>{item.name}</span>
                    <StatusDot dot={h.dot} className={cn("text-xs font-medium", h.text)}><span>{t(h.label)}</span></StatusDot>
                    <span className={cn("font-mono text-xs tabular-nums", badManifest ? "font-medium text-destructive" : "text-muted-foreground")} title={t("Manifest")}>
                      {item.manifest_status === "valid" ? `v${item.manifest?.api_version ?? "1.0"}` : badManifest ? t("Incompatible") : "—"}
                    </span>
                    <span className="truncate text-xs text-muted-foreground" title={item.manifest?.license ?? undefined}>{item.manifest?.license ?? "—"}</span>
                    <span className="truncate font-mono text-xs text-muted-foreground" title={caps.length ? `${t("{{label}}: ", { label: t("Required capabilities") })}${caps.join(", ")}` : undefined}>
                      {caps.length ? caps.join(" · ") : "—"}
                    </span>
                    <div className="flex items-center gap-2.5 font-mono text-xs text-muted-foreground tabular-nums md:justify-end">
                      {item.hook_warnings > 0 ? <Kv label={t("Warnings")} className="text-advice-warn">{item.hook_warnings}</Kv> : null}
                      {totalErrors > 0 ? <Kv label={t("Errors")} className="text-destructive">{totalErrors}</Kv> : null}
                      {item.load_time_ms != null ? <span className="min-w-14 text-right" title={t("Load time")}>{item.load_time_ms.toFixed(1)} ms</span> : null}
                    </div>
                  </div>
                  {disabledScripts ? <p className="mt-1.5 border-l-2 border-border pl-2.5 text-xs text-muted-foreground"><span className="font-medium text-foreground/85">{t("{{label}}: ", { label: t("Disabled reason") })}</span>{disabledScripts}</p> : null}
                  {reason ? <p className="mt-1.5 border-l-2 border-destructive/70 pl-2.5 text-xs [overflow-wrap:anywhere] text-destructive"><span className="font-medium">{t("{{label}}: ", { label: t("Manifest") })}</span>{reason}</p> : null}
                  {showLastError ? <p className="mt-1.5 overflow-x-auto border-l-2 border-destructive/70 pl-2.5 font-mono text-xs text-destructive">{item.last_error}</p> : null}
                  {recentErrors.length ? (
                    <ul className="mt-1.5 flex flex-col gap-1 border-l-2 border-destructive/70 pl-2.5 font-mono text-xs text-destructive">
                      {recentErrors.map((entry, idx) => (
                        <li key={`${entry.kind}-${entry.timestamp ?? idx}`} className="overflow-x-auto">
                          <span className="text-muted-foreground">[{entry.kind}]</span> {entry.message}
                          {entry.timestamp ? <span className="ml-2 text-muted-foreground">{entry.timestamp}</span> : null}
                        </li>
                      ))}
                    </ul>
                  ) : null}
                </li>
              )
            })}
          </ul>
        )}
      </section>
    </div>
  )
}
