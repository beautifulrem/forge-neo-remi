/**
 * Non-Node Multi-Stage Linear Pipeline Builder & Runner:
 * connected stages (`Prompt Upsample` -> `Base Generate` -> `Refine / Inpaint`
 * -> `Finish / Upscale / PiD`), each an inspector panel (`ui/layout/panel.ts`),
 * whisper-quiet inline cache status, `--glow` lamp CTA, and recent runs.
 * Lazily loaded.
 */
import { useMutation, useQuery } from "@tanstack/react-query"
import { Ban, ChevronRight, History, Pause, Play, Plus, Save } from "@/components/icons"
import { Fragment, useEffect, useMemo, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { api } from "@/api/endpoints"
import { useLoadFailure } from "@/api/load-failure"
import { LoadFailed } from "@/components/LoadFailed"
import { Button } from "@/components/ui/button"
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import { Input } from "@/components/ui/input"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { CATEGORY_LABELS } from "@/features/library/labels"
import { errorText, failureText } from "@/features/errors/error-text"
import { PUP_MODE_LABELS, type PupMode } from "@/features/prompt-editor/pup"
import { captureTabOverrides } from "@/features/recipes/capture"
import { chainRunQuery, chainsQuery, chainTemplatesQuery, refreshChains, storeChainRun } from "./api"
import { defaultStage, firstExecuteStage, planPipelineCache, STAGE_KINDS, STAGE_META, STARTER_PIPELINES } from "./cache-hash"
import { keepStageKey, stageKey, usePipelineDraft } from "./draft-store"
import { PipelineStageCard } from "./PipelineStageCard"
import { RecentPipelineRuns } from "./RecentPipelineRuns"
import type { ChainPreviewStage, ChainStatus, ChainTemplate, JobChain, StageKind, StageSpec } from "./types"

const MAX_STAGES = 4
const MIN_STAGES = 1

/** A run still moving (or paused): it can be paused/resumed or cancelled, not started again. */
const ACTIVE_STATUSES = new Set<ChainStatus>(["queued", "running", "paused"])
const PIPELINE_PUP_MODES = ["auto", "t2i", "i2i", "t2i_bbox", "vgl_json"] as const satisfies readonly PupMode[]
const STARTER_IDS = new Set(STARTER_PIPELINES.map((starter) => starter.id))

export function PipelineBuilder() {
  const { t } = useTranslation()
  const { name: draftName, setName, stages, setStages, activeRunId, setActiveRunId } = usePipelineDraft()
  const name = draftName ?? t(STARTER_PIPELINES[0]!.name)
  const activeRunQuery = useQuery({ ...chainRunQuery(activeRunId ?? ""), enabled: activeRunId !== null })
  const activeRunFailure = useLoadFailure(activeRunQuery)
  const activeRun = activeRunId !== null ? (activeRunQuery.data ?? null) : null
  const followRun = (chain: JobChain) => {
    storeChainRun(chain)
    setActiveRunId(chain.id)
  }
  const [preview, setPreview] = useState<{ key: string; stages: ChainPreviewStage[] } | { key: string; error: unknown } | null>(null)
  const [previewNonce, setPreviewNonce] = useState(0)
  const [saveOpen, setSaveOpen] = useState(false)
  // focused through the popover (`initialFocus`), not `autoFocus`, which made it the place to give the focus back to
  const templateRef = useRef<HTMLInputElement>(null)
  const [templateName, setTemplateName] = useState("")

  const chains = useQuery(chainsQuery)
  const chainsFailure = useLoadFailure(chains)
  const templates = useQuery(chainTemplatesQuery)

  // Debounced server cache preview whenever stages or the latest completed run change.
  const previewKey = useMemo(() => JSON.stringify([stages, activeRunId, activeRun?.updated_at, previewNonce]), [stages, activeRunId, activeRun?.updated_at, previewNonce])
  useEffect(() => {
    const controller = new AbortController()
    const timer = setTimeout(() => {
      void api.chains.preview({ stages, ...(activeRunId ? { chain_id: activeRunId } : {}) }, controller.signal).then(
        (res) => {
          if (!controller.signal.aborted) setPreview(res?.stages ? { key: previewKey, stages: res.stages } : null)
        },
        (error: unknown) => {
          if (!controller.signal.aborted) setPreview({ key: previewKey, error })
        },
      )
    }, 250)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [previewKey])

  const currentPreview = preview?.key === previewKey ? preview : null
  const activeServerPreview = currentPreview && "stages" in currentPreview ? currentPreview.stages : null
  const previewError = currentPreview && "error" in currentPreview ? currentPreview.error : null
  const plan = useMemo(
    () => planPipelineCache(stages, { previousRun: activeRun, serverPreview: activeServerPreview }),
    [stages, activeRun, activeServerPreview],
  )
  const cachedCount = plan.filter((s) => s.decision === "cached").length
  const executeCount = plan.filter((s) => s.decision === "execute").length
  const firstMod = firstExecuteStage(plan)

  const missingPipeline = { 404: t("The pipeline was deleted meanwhile.") }
  const onChainSuccess = (chain: JobChain, kind: "success" | "info", message: string) => {
    followRun(chain)
    refreshChains()
    toast[kind](message)
  }

  const run = useMutation({
    mutationFn: async (fromStage?: number) =>
      activeRun && fromStage !== undefined
        ? api.chains.rerun(activeRun.id, { stages, from_stage: fromStage })
        : api.chains.create({ name: name.trim() || t("Linear stage pipeline"), stages, run_now: true }),
    onSuccess: (chain) => onChainSuccess(chain, "success", t("Pipeline started")),
    onError: (error) => toast.error(t("Could not start pipeline"), { description: errorText(error, missingPipeline) }),
  })

  const pause = useMutation({
    mutationFn: (id: string) => api.chains.pause(id),
    onSuccess: (chain) => onChainSuccess(chain, "info", t("Paused")),
    onError: (error) => toast.error(t("Action failed"), { description: errorText(error, missingPipeline) }),
  })

  const resume = useMutation({
    mutationFn: (id: string) => api.chains.resume(id),
    onSuccess: (chain) => onChainSuccess(chain, "success", t("Pipeline started")),
    onError: (error) => toast.error(t("Action failed"), { description: errorText(error, missingPipeline) }),
  })

  const cancel = useMutation({
    mutationFn: (id: string) => api.chains.cancel(id),
    onSuccess: (chain) => onChainSuccess(chain, "info", t("Pipeline cancelled")),
    onError: (error) => toast.error(t("Could not cancel pipeline"), { description: errorText(error, missingPipeline) }),
  })

  const saveTemplate = useMutation({
    mutationFn: (title: string) => api.chains.createTemplate({ name: title, stages }),
    onSuccess: () => {
      refreshChains()
      setTemplateName("")
      setSaveOpen(false)
      toast.success(t("Template saved"))
    },
    onError: (error) => toast.error(t("Could not save template"), { description: errorText(error) }),
  })

  const deleteTemplate = useMutation({
    mutationFn: (id: string) => api.chains.deleteTemplate(id),
    onSuccess: () => {
      refreshChains()
      toast.success(t("Template deleted"))
    },
    onError: (error) => toast.error(t("Could not delete template"), { description: errorText(error, { 404: t("The template was deleted meanwhile.") }) }),
  })

  const updateStage = (index: number, updater: (prev: StageSpec) => StageSpec) => {
    setStages((prev) => prev.map((stage, i) => (i === index ? keepStageKey(stage, updater(stage)) : stage)))
  }

  // The move button just used, to keep the focus on once its card has moved (the other one when
  // the card reached the end and this one is disabled).
  const trackRef = useRef<HTMLOListElement>(null)
  const movedRef = useRef<{ key: number; direction: "earlier" | "later" } | null>(null)
  useEffect(() => {
    const moved = movedRef.current
    movedRef.current = null
    if (!moved) return
    const card = trackRef.current?.querySelector(`[data-stage-key="${moved.key}"]`)
    const buttons = [...(card?.querySelectorAll<HTMLButtonElement>("[data-move]") ?? [])]
    const same = buttons.find((button) => button.dataset.move === moved.direction)
    const target = same && !same.disabled ? same : buttons.find((button) => !button.disabled)
    target?.focus()
  }, [stages])

  const moveStage = (from: number, to: number) => {
    if (to < 0 || to >= stages.length) return
    const stage = stages[from]
    if (stage) movedRef.current = { key: stageKey(stage), direction: to < from ? "earlier" : "later" }
    setStages((prev) => {
      const next = [...prev]
      const [moved] = next.splice(from, 1)
      next.splice(to, 0, moved!)
      return next
    })
  }

  const removeStage = (index: number) => {
    if (stages.length <= MIN_STAGES) return
    setStages((prev) => prev.filter((_, i) => i !== index))
  }

  const addStage = (kind: StageKind) => {
    if (stages.length >= MAX_STAGES) return
    setStages((prev) => [...prev, defaultStage(kind)])
  }

  const pullFromForm = (index: number) => {
    const stage = stages[index]
    if (!stage) return
    const tab = stage.tab ?? STAGE_META[stage.kind].defaultTab ?? "txt2img"
    // the form is read after an await: by then the stage may sit elsewhere (moved) or be gone
    const key = stageKey(stage)
    captureTabOverrides(tab).then(
      (captured) => {
        if (!usePipelineDraft.getState().stages.some((s) => stageKey(s) === key)) return
        setStages((prev) =>
          prev.map((s) =>
            stageKey(s) === key
              ? keepStageKey(s, { ...s, tab, core: { ...s.core, ...captured.core_patch }, scripts: { ...s.scripts, ...captured.scripts_patch } })
              : s,
          ),
        )
        toast.success(t("Pulled overrides from {{tab}}", { tab: t(CATEGORY_LABELS[tab]) }))
      },
      (error: unknown) => toast.error(t("Could not read the form"), { description: failureText(error) }),
    )
  }

  // the built-in starters are named in the current language; saved templates keep the name they were given
  const templateLabel = (template: Pick<ChainTemplate, "id" | "name">) => (STARTER_IDS.has(template.id) ? t(template.name) : template.name)
  const loadTemplate = (template: Pick<ChainTemplate, "id" | "name" | "stages">) => {
    setName(templateLabel(template))
    setStages(template.stages.map((s) => structuredClone(s)))
    setActiveRunId(null)
  }

  const loadRun = (chain: JobChain) => {
    setName(chain.name)
    setStages(
      chain.stages.map(({ kind, name: stageName, enabled, tab, core, scripts, config }) => ({
        kind,
        name: stageName,
        enabled,
        tab,
        core: core ? { ...core } : undefined,
        scripts: scripts ? structuredClone(scripts) : undefined,
        config: config ? { ...config } : undefined,
      })),
    )
    followRun(chain)
  }

  // the built-in starters always, then the templates the server keeps (only saved ones)
  const savedTemplates = (templates.data ?? []).filter((tpl) => !STARTER_IDS.has(tpl.id))
  const pupModeItems = PIPELINE_PUP_MODES.map((mode) => ({ value: mode, label: t(PUP_MODE_LABELS[mode]) }))

  return (
    <div className="flex flex-col gap-5">
      {/* Command bar: the stages' hairlines separate it from them */}
      <div className="flex flex-wrap items-center gap-2">
        <Input
          value={name}
          onChange={(event) => setName(event.target.value)}
          aria-label={t("Pipeline name")}
          placeholder={t("Pipeline name")}
          className="h-7 min-w-48 flex-1 text-[0.8rem] font-medium sm:max-w-xs"
        />

        <DropdownMenu>
          <DropdownMenuTrigger render={<Button variant="outline" size="sm" className="h-7 gap-1.5 px-2.5 text-xs" />}>
            <History className="size-3.5" aria-hidden />
            {t("Templates")}
          </DropdownMenuTrigger>
          <DropdownMenuContent align="start" className="min-w-64">
            {[...STARTER_PIPELINES, ...(savedTemplates.length > 0 ? [null] : []), ...savedTemplates].map((tpl) =>
              tpl === null ? (
                <DropdownMenuSeparator key="saved" />
              ) : (
                <DropdownMenuItem key={tpl.id} onClick={() => loadTemplate(tpl)} title={templateLabel(tpl)}>
                  <span title={templateLabel(tpl)} className="truncate">
                    {templateLabel(tpl)}
                  </span>
                </DropdownMenuItem>
              ),
            )}
            {savedTemplates.length > 0 ? (
              <>
                <DropdownMenuSeparator />
                {/* its own submenu: a delete button inside a load item could not be reached from the keyboard */}
                <DropdownMenuSub>
                  {/* text only, like the templates above it: one menu is all text or all iconed */}
                  <DropdownMenuSubTrigger>{t("Delete template")}</DropdownMenuSubTrigger>
                  <DropdownMenuSubContent className="min-w-48">
                    {savedTemplates.map((tpl) => (
                      <DropdownMenuItem key={tpl.id} variant="destructive" disabled={deleteTemplate.isPending} onClick={() => deleteTemplate.mutate(tpl.id)} title={tpl.name}>
                        <span title={tpl.name} className="truncate">
                          {tpl.name}
                        </span>
                      </DropdownMenuItem>
                    ))}
                  </DropdownMenuSubContent>
                </DropdownMenuSub>
              </>
            ) : null}
          </DropdownMenuContent>
        </DropdownMenu>

        <Popover open={saveOpen} onOpenChange={setSaveOpen}>
          <PopoverTrigger render={<Button variant="outline" size="sm" className="h-7 gap-1.5 px-2.5 text-xs" />}>
            <Save className="size-3.5" aria-hidden />
            {t("Save template")}
          </PopoverTrigger>
          <PopoverContent aria-label={t("Save template")} align="start" className="w-64 p-3" initialFocus={templateRef}>
            <form
              className="flex flex-col gap-2"
              onSubmit={(event) => {
                event.preventDefault()
                const title = (templateName || name).trim()
                if (title && !saveTemplate.isPending) saveTemplate.mutate(title)
              }}
            >
              <Input
                value={templateName}
                onChange={(event) => setTemplateName(event.target.value)}
                placeholder={name || t("Pipeline name")}
                aria-label={t("Pipeline name")}
                className="h-7 text-xs"
                ref={templateRef}
              />
              <div className="flex justify-end gap-1.5">
                <Button type="button" variant="ghost" size="sm" className="h-7" onClick={() => setSaveOpen(false)}>
                  {t("Cancel")}
                </Button>
                <Button type="submit" size="sm" className="h-7" disabled={saveTemplate.isPending}>
                  {t("Save")}
                </Button>
              </div>
            </form>
          </PopoverContent>
        </Popover>

        {stages.length < MAX_STAGES ? (
          <DropdownMenu>
            <DropdownMenuTrigger render={<Button variant="outline" size="sm" className="h-7 gap-1.5 px-2.5 text-xs" />}>
              <Plus className="size-3.5" aria-hidden />
              {t("Add stage")}
            </DropdownMenuTrigger>
            <DropdownMenuContent align="start" className="min-w-48">
              {STAGE_KINDS.map((kind) => (
                <DropdownMenuItem key={kind} onClick={() => addStage(kind)}>
                  {t(STAGE_META[kind].label)}
                </DropdownMenuItem>
              ))}
            </DropdownMenuContent>
          </DropdownMenu>
        ) : null}

        <div className="ml-auto flex items-center gap-2.5">
          <span className="hidden font-mono text-xs text-muted-foreground tabular-nums sm:inline">
            {t("{{cached}} cached · {{execute}} to run", { cached: cachedCount, execute: executeCount })}
          </span>
          {activeRun && ACTIVE_STATUSES.has(activeRun.status) ? (
            <>
              {activeRun.status === "paused" ? (
                <Button
                  variant="outline"
                  size="sm"
                  className="h-7 gap-1.5 px-3 text-xs"
                  disabled={resume.isPending || cancel.isPending}
                  onClick={() => resume.mutate(activeRun.id)}
                >
                  <Play className="size-3.5" aria-hidden />
                  {t("Resume")}
                </Button>
              ) : (
                <Button
                  variant="outline"
                  size="sm"
                  className="h-7 gap-1.5 px-3 text-xs"
                  disabled={pause.isPending || cancel.isPending}
                  onClick={() => pause.mutate(activeRun.id)}
                >
                  <Pause className="size-3.5" aria-hidden />
                  {t("Pause")}
                </Button>
              )}
              <Button
                variant="destructive"
                size="sm"
                className="h-7 gap-1.5 px-3 text-xs"
                disabled={cancel.isPending || pause.isPending || resume.isPending}
                onClick={() => cancel.mutate(activeRun.id)}
              >
                <Ban className="size-3.5" aria-hidden />
                {t("Cancel pipeline")}
              </Button>
            </>
          ) : (
            <Button
              size="sm"
              variant="glow"
              className="h-7 gap-1.5 px-3.5 text-xs font-medium"
              disabled={run.isPending || stages.every((s) => s.enabled === false)}
              onClick={() => run.mutate(activeRun && firstMod !== null ? firstMod : undefined)}
            >
              <Play className="size-3.5" aria-hidden />
              {activeRun && cachedCount > 0 && executeCount > 0 ? t("Re-run modified") : t("Run pipeline")}
            </Button>
          )}
        </div>
      </div>

      {activeRunId !== null && (activeRunFailure !== null || activeRunQuery.isError) ? (
        <LoadFailed
          error={activeRunFailure?.error ?? activeRunQuery.error}
          retrying={activeRunFailure?.retrying ?? activeRunQuery.isFetching}
          onRetry={() => void activeRunQuery.refetch()}
          className="py-1"
        />
      ) : null}

      {previewError ? <LoadFailed error={previewError} onRetry={() => setPreviewNonce((n) => n + 1)} className="py-1" /> : null}

      {/* Connected linear stage track */}
      <ol ref={trackRef} className="grid grid-cols-1 gap-x-4 gap-y-5 lg:grid-cols-2 xl:flex xl:items-stretch xl:gap-0">
        {stages.map((stage, index) => {
          const planned = plan[index]!
          // the run's stage at this place only while this card still is that stage (not after a move or an edit),
          // or when that stage failed so its error stays visible on the card
          const atIndex = activeRun?.stages[index]
          const runStage = atIndex && atIndex.kind === stage.kind && (planned.decision !== "execute" || atIndex.status === "failed") ? atIndex : undefined

          return (
            <Fragment key={stageKey(stage)}>
              <PipelineStageCard
                stage={stage}
                index={index}
                stageCount={stages.length}
                minStages={MIN_STAGES}
                planned={planned}
                runStage={runStage}
                hasActiveRun={activeRun !== null}
                runPending={run.isPending}
                pupModeItems={pupModeItems}
                onUpdate={(updater) => updateStage(index, updater)}
                onPullFromForm={() => pullFromForm(index)}
                onRerunFromStage={() => run.mutate(index)}
                onMoveEarlier={() => moveStage(index, index - 1)}
                onMoveLater={() => moveStage(index, index + 1)}
                onRemove={() => removeStage(index)}
              />

              {/* Horizontal flow connector on desktop, level with the stage headers */}
              {index < stages.length - 1 ? (
                <li aria-hidden className="hidden w-7 shrink-0 justify-center pt-3 xl:flex">
                  <div className="flex h-7 w-full items-center">
                    <span className="h-px flex-1 bg-border" />
                    <ChevronRight className="-ml-1.5 size-3.5 shrink-0 text-muted-foreground/60" />
                  </div>
                </li>
              ) : null}
            </Fragment>
          )
        })}
      </ol>

      <RecentPipelineRuns
        items={chains.data?.items}
        isPending={chains.isPending}
        failure={chainsFailure}
        onRetry={() => void chains.refetch()}
        onLoadRun={loadRun}
      />
    </div>
  )
}
