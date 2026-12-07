/** Recent pipeline runs list and stage-aware failure reason line. */
import { useTranslation } from "react-i18next"
import { api } from "@/api/endpoints"
import type { LoadFailure } from "@/api/load-failure"
import { LoadFailed } from "@/components/LoadFailed"
import { Button } from "@/components/ui/button"
import { serverText } from "@/features/errors/error-text"
import { cn } from "@/lib/utils"
import { panelClass, panelTitleClass } from "@/ui/layout/panel"
import { type ChainStatus, type JobChain, STAGE_META } from "./cache-hash"

const CHAIN_STATUS_LABEL: Record<ChainStatus, string> = { queued: "Queued", running: "Running", paused: "Paused", completed: "Completed", failed: "Failed", cancelled: "Cancelled" }

export function RecentPipelineRuns({ items, isPending, failure, onRetry, onLoadRun }: {
  items: JobChain[] | undefined; isPending: boolean; failure: LoadFailure | null; onRetry: () => void; onLoadRun: (chain: JobChain) => void
}) {
  const { t, i18n } = useTranslation()
  return (
    <section className={cn("flex flex-col gap-1", panelClass(0))} aria-label={t("Recent pipeline runs")}>
      <div className="flex min-h-8 items-center justify-between">
        <h3 className={panelTitleClass(0)}>
          {t("Recent pipeline runs")}
          {items ? <span className="ml-2 font-mono text-xs font-normal text-muted-foreground tabular-nums">{items.length}</span> : null}
        </h3>
      </div>
      {failure ? (
        <LoadFailed error={failure.error} retrying={failure.retrying} onRetry={onRetry} className="py-2" />
      ) : isPending ? (
        <p role="status" className="py-3 text-xs text-muted-foreground">{t("Loading…")}</p>
      ) : !items?.length ? (
        <p className="py-3 text-xs text-muted-foreground">{t("No pipeline runs yet")}</p>
      ) : (
        <ul className="divide-y divide-border/70">
          {items.map((chain) => {
            const reused = chain.stages.filter((s) => s.cached).length
            const outputs = chain.stages.flatMap((s) => s.output_file_ids ?? []).slice(-4)
            const errStage = chain.error ? (chain.stages.find((s) => s.error === chain.error) ?? chain.stages[chain.current_stage]) : undefined
            const errReason = chain.error ? serverText(chain.error, i18n.language) : ""
            return (
              <li key={chain.id} className="flex flex-wrap items-center gap-3 py-2.5">
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
                    <span title={chain.name} className="truncate text-[0.8rem] font-medium text-foreground">{chain.name}</span>
                    <span className="inline-flex items-center gap-1.5 font-mono text-xs text-muted-foreground">
                      <span className={cn("size-1.5 rounded-full", chain.status === "completed" ? "bg-success" : chain.status === "failed" ? "bg-destructive" : "bg-warning")} aria-hidden />
                      {t(CHAIN_STATUS_LABEL[chain.status])}
                    </span>
                    {reused > 0 ? <span className="font-mono text-xs text-success tabular-nums">· {t("{{reused}}/{{total}} cached", { reused, total: chain.total_stages })}</span> : null}
                  </div>
                  <p className="mt-0.5 text-xs text-muted-foreground">{chain.stages.map((s) => t(STAGE_META[s.kind]?.label ?? s.kind)).join(" → ")}</p>
                  {chain.error ? (
                    <p className={cn("mt-0.5 text-xs [overflow-wrap:anywhere]", chain.status === "failed" ? "text-destructive" : "text-muted-foreground")}>
                      {errStage ? t("Stage {{n}} ({{name}}): {{reason}}", { n: errStage.index + 1, name: t(STAGE_META[errStage.kind]?.label ?? errStage.kind), reason: errReason }) : errReason}
                    </p>
                  ) : null}
                </div>
                {outputs.length ? (
                  <div className="flex items-center gap-1">
                    {outputs.map((id) => <img key={id} src={api.thumbUrl(id, 64)} alt="" className="size-9 rounded-sm bg-checker object-cover ring-1 ring-border" />)}
                  </div>
                ) : null}
                <Button variant="outline" size="sm" className="h-7 px-2.5 text-xs" onClick={() => onLoadRun(chain)}>{t("Load into builder")}</Button>
              </li>
            )
          })}
        </ul>
      )}
    </section>
  )
}
