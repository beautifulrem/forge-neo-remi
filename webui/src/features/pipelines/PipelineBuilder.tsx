/** Non-node multi-stage linear pipeline builder and runner (lazy chunk). */
import { useQuery } from "@tanstack/react-query"
import { Ban, ChevronRight, History, Pause, Play, Plus, Save } from "@/components/icons"
import { Fragment, useEffect, useMemo, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { api } from "@/api/endpoints"
import { useLoadFailure } from "@/api/load-failure"
import { onWsEvent } from "@/api/ws"
import { LoadFailed } from "@/components/LoadFailed"
import { NamePopover } from "@/components/NamePopover"
import { Button } from "@/components/ui/button"
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuSeparator, DropdownMenuSub, DropdownMenuSubContent, DropdownMenuSubTrigger, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { Input } from "@/components/ui/input"
import { failureText } from "@/features/errors/error-text"
import { CATEGORY_LABELS } from "@/features/library/labels"
import { PUP_MODE_LABELS, type PupMode } from "@/features/prompt-editor/pup"
import { captureTabOverrides } from "@/features/recipes/capture"
import { useActionMutation } from "@/lib/use-action-mutation"
import {
  type ChainPreviewStage, chainRunQuery, chainsQuery, type ChainStatus, type ChainTemplate, chainTemplatesQuery, defaultStage,
  type JobChain, keepStageKey, planPipelineCache, refreshChains, serverPlanMatches, STAGE_KINDS, STAGE_META, stageKey,
  STARTER_PIPELINES, storeChainRun, usePipelineDraft,
} from "./cache-hash"
import { PipelineStageCard } from "./PipelineStageCard"
import { RecentPipelineRuns } from "./RecentPipelineRuns"

const MAX_STAGES = 4
const MIN_STAGES = 1
const ACTIVE_STATUSES = new Set<ChainStatus>(["queued", "running", "paused"])
const PIPELINE_PUP_MODES = ["auto", "t2i", "i2i", "t2i_bbox", "vgl_json"] as const satisfies readonly PupMode[]
const STARTER_IDS = new Set(STARTER_PIPELINES.map((s) => s.id))

export function PipelineBuilder() {
  const { t } = useTranslation()
  const { name: draftName, setName, stages, setStages, activeRunId, setActiveRunId } = usePipelineDraft()
  const name = draftName ?? t(STARTER_PIPELINES[0]!.name)
  const activeRunQuery = useQuery({ ...chainRunQuery(activeRunId ?? ""), enabled: activeRunId !== null })
  const activeRunFailure = useLoadFailure(activeRunQuery)
  const activeRun = activeRunId !== null ? (activeRunQuery.data ?? null) : null
  const followRun = (chain: JobChain) => { storeChainRun(chain); setActiveRunId(chain.id) }

  const [preview, setPreview] = useState<{ key: string; stages: ChainPreviewStage[] } | { key: string; error: unknown } | null>(null)
  const [previewNonce, setPreviewNonce] = useState(0)
  const [forceIndex, setForceIndex] = useState<number | null>(null)
  const [saveOpen, setSaveOpen] = useState(false)
  const [templateName, setTemplateName] = useState("")
  const chains = useQuery(chainsQuery)
  const templates = useQuery(chainTemplatesQuery)

  // A chosen "run from stage N" survives only while the draft it was picked on does.
  const [forceKey, setForceKey] = useState({ stages, activeRunId })
  if (forceKey.stages !== stages || forceKey.activeRunId !== activeRunId) {
    setForceKey({ stages, activeRunId })
    if (forceIndex !== null) setForceIndex(null)
  }

  // What the stages hash against changed under us: the plan must be re-asked.
  useEffect(() => {
    const bump = () => setPreviewNonce((n) => n + 1)
    const offs = [onWsEvent("options.changed", bump), onWsEvent("model.loaded", bump), onWsEvent("hello", bump)]
    return () => offs.forEach((off) => off())
  }, [])

  const previewKey = useMemo(() => JSON.stringify([stages, activeRunId, activeRun?.updated_at, previewNonce, forceIndex]), [stages, activeRunId, activeRun?.updated_at, previewNonce, forceIndex])
  useEffect(() => {
    const controller = new AbortController()
    const timer = setTimeout(() => {
      void api.chains.preview({ stages, ...(activeRunId ? { chain_id: activeRunId } : {}), ...(forceIndex !== null ? { from_stage: forceIndex } : {}) }, controller.signal).then(
        (res) => { if (!controller.signal.aborted) setPreview(res?.stages ? { key: previewKey, stages: res.stages } : null) },
        (error: unknown) => { if (!controller.signal.aborted) setPreview({ key: previewKey, error }) },
      )
    }, 250)
    return () => { clearTimeout(timer); controller.abort() }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [previewKey])

  const currentPreview = preview?.key === previewKey ? preview : null
  const activeServerPreview = currentPreview && "stages" in currentPreview ? currentPreview.stages : null
  const previewError = currentPreview && "error" in currentPreview ? currentPreview.error : null
  const planConfirmed = activeServerPreview !== null && serverPlanMatches(stages, activeServerPreview)
  const plan = useMemo(() => planPipelineCache(stages, { previousRun: activeRun, serverPreview: planConfirmed ? activeServerPreview : null, forceFromStage: forceIndex }), [stages, activeRun, activeServerPreview, planConfirmed, forceIndex])
  const cachedCount = plan.filter((s) => s.decision === "cached").length
  const executeCount = plan.filter((s) => s.decision === "execute").length
  const estimated = !planConfirmed

  const missingPipeline = { 404: t("The pipeline was deleted meanwhile.") }
  const onChainSuccess = (chain: JobChain, kind: "success" | "info", msg: string) => { followRun(chain); refreshChains(); toast[kind](msg) }

  const run = useActionMutation({
    mutationFn: (fromStage?: number) =>
      activeRunId
        ? api.chains.rerun(activeRunId, { stages, ...(fromStage === undefined ? {} : { from_stage: fromStage }) })
        : api.chains.create({ name: name.trim() || t("Linear stage pipeline"), stages, run_now: true }),
    onSuccess: (chain) => { setForceIndex(null); onChainSuccess(chain, "success", t("Pipeline started")) },
    error: t("Could not start pipeline"),
    errorMap: missingPipeline,
  })
  const control = useActionMutation({
    mutationFn: ({ action, id }: { action: "pause" | "resume" | "cancel"; id: string }) => api.chains[action](id),
    onSuccess: (chain, { action }) => onChainSuccess(chain, action === "resume" ? "success" : "info", action === "pause" ? t("Paused") : action === "resume" ? t("Pipeline started") : t("Pipeline cancelled")),
    error: (_err, { action }) => (action === "cancel" ? t("Could not cancel pipeline") : t("Action failed")),
    errorMap: missingPipeline,
  })
  const saveTemplate = useActionMutation({
    mutationFn: (title: string) => api.chains.createTemplate({ name: title, stages }),
    onSuccess: () => { refreshChains(); setTemplateName(""); setSaveOpen(false) },
    success: t("Template saved"),
    error: t("Could not save template"),
  })
  const deleteTemplate = useActionMutation({
    mutationFn: (id: string) => api.chains.deleteTemplate(id),
    onSuccess: refreshChains,
    success: t("Template deleted"),
    error: t("Could not delete template"),
    errorMap: { 404: t("The template was deleted meanwhile.") },
  })

  const trackRef = useRef<HTMLOListElement>(null)
  const movedRef = useRef<{ key: number; direction: "earlier" | "later" } | null>(null)
  useEffect(() => {
    const moved = movedRef.current
    movedRef.current = null
    if (!moved) return
    const buttons = [...(trackRef.current?.querySelector(`[data-stage-key="${moved.key}"]`)?.querySelectorAll<HTMLButtonElement>("[data-move]") ?? [])]
    const same = buttons.find((b) => b.dataset.move === moved.direction)
    ;(same && !same.disabled ? same : buttons.find((b) => !b.disabled))?.focus()
  }, [stages])

  const moveStage = (from: number, to: number) => {
    if (to < 0 || to >= stages.length) return
    if (stages[from]) movedRef.current = { key: stageKey(stages[from]), direction: to < from ? "earlier" : "later" }
    setStages((prev) => { const next = [...prev]; const [m] = next.splice(from, 1); next.splice(to, 0, m!); return next })
  }

  const pullFromForm = (index: number) => {
    const stage = stages[index]
    if (!stage) return
    const tab = stage.tab ?? STAGE_META[stage.kind].defaultTab ?? "txt2img"
    const key = stageKey(stage)
    captureTabOverrides(tab).then(
      (cap) => {
        if (!usePipelineDraft.getState().stages.some((s) => stageKey(s) === key)) return
        setStages((prev) => prev.map((s) => (stageKey(s) === key ? keepStageKey(s, { ...s, tab, core: { ...s.core, ...cap.core_patch }, scripts: { ...s.scripts, ...cap.scripts_patch } }) : s)))
        toast.success(t("Pulled overrides from {{tab}}", { tab: t(CATEGORY_LABELS[tab]) }))
      },
      (err: unknown) => toast.error(t("Could not read the form"), { description: failureText(err) }),
    )
  }

  const templateLabel = (tpl: Pick<ChainTemplate, "id" | "name">) => (STARTER_IDS.has(tpl.id) ? t(tpl.name) : tpl.name)
  const savedTemplates = (templates.data ?? []).filter((tpl) => !STARTER_IDS.has(tpl.id))
  const pupModeItems = PIPELINE_PUP_MODES.map((m) => ({ value: m, label: t(PUP_MODE_LABELS[m]) }))

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-wrap items-center gap-2">
        <Input value={name} onChange={(e) => setName(e.target.value)} aria-label={t("Pipeline name")} placeholder={t("Pipeline name")} className="h-7 min-w-48 flex-1 text-[0.8rem] font-medium sm:max-w-xs" />

        <DropdownMenu>
          <DropdownMenuTrigger render={<Button variant="outline" size="sm" className="h-7 gap-1.5 px-2.5 text-xs" />}><History className="size-3.5" aria-hidden />{t("Templates")}</DropdownMenuTrigger>
          <DropdownMenuContent align="start" className="min-w-64">
            {[...STARTER_PIPELINES, ...(savedTemplates.length ? [null] : []), ...savedTemplates].map((tpl) =>
              tpl === null ? <DropdownMenuSeparator key="saved" /> : (
                <DropdownMenuItem key={tpl.id} title={templateLabel(tpl)} onClick={() => { setName(templateLabel(tpl)); setStages(tpl.stages.map((s) => structuredClone(s))); setActiveRunId(null) }}>
                  <span title={templateLabel(tpl)} className="truncate">{templateLabel(tpl)}</span>
                </DropdownMenuItem>
              ),
            )}
            {savedTemplates.length ? (
              <>
                <DropdownMenuSeparator />
                <DropdownMenuSub>
                  <DropdownMenuSubTrigger>{t("Delete template")}</DropdownMenuSubTrigger>
                  <DropdownMenuSubContent className="min-w-48">
                    {savedTemplates.map((tpl) => (
                      <DropdownMenuItem key={tpl.id} variant="destructive" disabled={deleteTemplate.isPending} onClick={() => deleteTemplate.mutate(tpl.id)} title={tpl.name}>
                        <span title={tpl.name} className="truncate">{tpl.name}</span>
                      </DropdownMenuItem>
                    ))}
                  </DropdownMenuSubContent>
                </DropdownMenuSub>
              </>
            ) : null}
          </DropdownMenuContent>
        </DropdownMenu>

        <NamePopover
          open={saveOpen} onOpenChange={setSaveOpen} ariaLabel={t("Save template")} inputLabel={t("Pipeline name")} placeholder={name || t("Pipeline name")}
          value={templateName} onValueChange={setTemplateName} submitLabel={t("Save")} submitDisabled={saveTemplate.isPending}
          onSubmit={() => { const title = (templateName || name).trim(); if (title && !saveTemplate.isPending) saveTemplate.mutate(title) }}
          trigger={<Button variant="outline" size="sm" className="h-7 gap-1.5 px-2.5 text-xs"><Save className="size-3.5" aria-hidden />{t("Save template")}</Button>}
        />

        {stages.length < MAX_STAGES ? (
          <DropdownMenu>
            <DropdownMenuTrigger render={<Button variant="outline" size="sm" className="h-7 gap-1.5 px-2.5 text-xs" />}><Plus className="size-3.5" aria-hidden />{t("Add stage")}</DropdownMenuTrigger>
            <DropdownMenuContent align="start" className="min-w-48">
              {STAGE_KINDS.map((kind) => <DropdownMenuItem key={kind} onClick={() => setStages((p) => (p.length < MAX_STAGES ? [...p, defaultStage(kind)] : p))}>{t(STAGE_META[kind].label)}</DropdownMenuItem>)}
            </DropdownMenuContent>
          </DropdownMenu>
        ) : null}

        <div className="ml-auto flex items-center gap-2.5">
          <span className="hidden font-mono text-xs text-muted-foreground tabular-nums sm:inline">
            {estimated ? <span>{t("Estimate")} </span> : null}
            <span>{t("{{cached}} cached · {{execute}} to run", { cached: cachedCount, execute: executeCount })}</span>
          </span>
          {activeRun && ACTIVE_STATUSES.has(activeRun.status) ? (
            <>
              <Button variant="outline" size="sm" className="h-7 gap-1.5 px-3 text-xs" disabled={control.isPending} onClick={() => control.mutate({ action: activeRun.status === "paused" ? "resume" : "pause", id: activeRun.id })}>
                {activeRun.status === "paused" ? <Play className="size-3.5" aria-hidden /> : <Pause className="size-3.5" aria-hidden />}
                {activeRun.status === "paused" ? t("Resume") : t("Pause")}
              </Button>
              <Button variant="destructive" size="sm" className="h-7 gap-1.5 px-3 text-xs" disabled={control.isPending} onClick={() => control.mutate({ action: "cancel", id: activeRun.id })}>
                <Ban className="size-3.5" aria-hidden />{t("Cancel pipeline")}
              </Button>
            </>
          ) : (
            <>
              {activeRun ? (
                <Button variant="outline" size="sm" className="h-7 gap-1.5 px-2.5 text-xs" onClick={() => setActiveRunId(null)}>
                  {t("New run")}
                </Button>
              ) : null}
              {forceIndex !== null ? (
                <Button variant="outline" size="sm" className="h-7 gap-1.5 px-2.5 text-xs" disabled={run.isPending} onClick={() => setForceIndex(null)}>
                  {t("Cancel")}
                </Button>
              ) : null}
              <Button size="sm" variant="glow" className="h-7 gap-1.5 px-3.5 text-xs font-medium" disabled={run.isPending || stages.every((s) => s.enabled === false)} onClick={() => run.mutate(forceIndex ?? undefined)}>
                <Play className="size-3.5" aria-hidden />
                {forceIndex !== null ? t("Run from stage {{n}}", { n: forceIndex + 1 }) : activeRun && cachedCount > 0 && executeCount > 0 ? t("Re-run modified") : t("Run pipeline")}
              </Button>
            </>
          )}
        </div>
      </div>

      {activeRunId !== null && (activeRunFailure !== null || activeRunQuery.isError) ? (
        <LoadFailed error={activeRunFailure?.error ?? activeRunQuery.error} retrying={activeRunFailure?.retrying ?? activeRunQuery.isFetching} onRetry={() => void activeRunQuery.refetch()} className="py-1" />
      ) : null}
      {previewError ? <LoadFailed error={previewError} onRetry={() => setPreviewNonce((n) => n + 1)} className="py-1" /> : null}

      <ol ref={trackRef} className="grid grid-cols-1 gap-x-4 gap-y-5 lg:grid-cols-2 xl:flex xl:items-stretch xl:gap-0">
        {stages.map((stage, index) => {
          const planned = plan[index]!
          const atIndex = activeRun?.stages[index]
          const runStage = atIndex && atIndex.kind === stage.kind && (planned.decision !== "execute" || atIndex.status === "failed") ? atIndex : undefined
          return (
            <Fragment key={stageKey(stage)}>
              <PipelineStageCard
                stage={stage} index={index} stageCount={stages.length} minStages={MIN_STAGES} planned={planned} runStage={runStage}
                hasActiveRun={activeRun !== null} runActive={activeRun !== null && ACTIVE_STATUSES.has(activeRun.status)} runPending={run.isPending} estimated={estimated} pupModeItems={pupModeItems}
                onUpdate={(updater) => setStages((prev) => prev.map((s, i) => (i === index ? keepStageKey(s, updater(s)) : s)))}
                onPullFromForm={() => pullFromForm(index)}
                onRerunFromStage={() => setForceIndex(index)}
                onMoveEarlier={() => moveStage(index, index - 1)}
                onMoveLater={() => moveStage(index, index + 1)}
                onRemove={() => setStages((prev) => (prev.length > MIN_STAGES ? prev.filter((_, i) => i !== index) : prev))}
              />
              {index < stages.length - 1 ? (
                <li aria-hidden className="hidden w-7 shrink-0 justify-center pt-3 xl:flex">
                  <div className="flex h-7 w-full items-center"><span className="h-px flex-1 bg-border" /><ChevronRight className="-ml-1.5 size-3.5 shrink-0 text-muted-foreground/60" /></div>
                </li>
              ) : null}
            </Fragment>
          )
        })}
      </ol>

      <RecentPipelineRuns
        query={chains}
        onLoadRun={(chain) => {
          setName(chain.name)
          setStages(chain.stages.map(({ kind, name: n, enabled, tab, core, scripts, config }) => ({
            kind, name: n, enabled, tab, core: core ? { ...core } : undefined, scripts: scripts ? structuredClone(scripts) : undefined, config: config ? { ...config } : undefined,
          })))
          followRun(chain)
        }}
      />
    </div>
  )
}
