/** Single stage card in `PipelineBuilder`: enable toggle, inline cache/run status, parameter fields, and reorder/rerun actions. */
import { ArrowDown, ArrowUp, CircleCheck, CircleX, ClipboardPaste, RotateCw, Trash2 } from "@/components/icons"
import { type ComponentProps, useId, useState } from "react"
import { useTranslation } from "react-i18next"
import { api } from "@/api/endpoints"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { OptionSelect } from "@/components/ui/select"
import { Switch } from "@/components/ui/switch"
import { serverText } from "@/features/errors/error-text"
import { cn } from "@/lib/utils"
import { panelClass, panelTitleClass } from "@/ui/layout/panel"
import { type PlannedStageCache, STAGE_META, stageKey, type StageRun, type StageSpec } from "./cache-hash"

const numOr = (v: unknown, fb: number) => (v == null || (typeof v === "string" && !v.trim()) ? fb : Number.isFinite(Number(v)) ? Number(v) : fb)

const STATUS_BADGE = {
  failed: { dot: "bg-destructive", cls: "font-medium text-destructive", label: "Failed" },
  cached: { dot: "bg-success", cls: "font-medium text-success", label: "Reused from cached output" },
  execute: { dot: "bg-primary", cls: "text-muted-foreground", label: "Will execute" },
  skipped: { dot: "bg-muted-foreground/45", cls: "text-muted-foreground", label: "Stage skipped" },
} as const

function StageNumber({ value, onCommit, ...props }: Omit<ComponentProps<typeof Input>, "value" | "onChange" | "type"> & { value: number; onCommit: (value: number) => void }) {
  const [text, setText] = useState(String(value))
  const [shown, setShown] = useState(value)
  if (value !== shown) { setShown(value); setText(String(value)) }
  return (
    <Input
      {...props} type="number" value={text}
      onChange={(e) => {
        const next = e.target.value
        setText(next)
        const n = next.trim() === "" ? Number.NaN : Number(next)
        if (Number.isFinite(n)) { setShown(n); onCommit(n) }
      }}
      onBlur={(e) => {
        if (!Number.isFinite(text.trim() === "" ? Number.NaN : Number(text))) setText(String(value))
        props.onBlur?.(e)
      }}
    />
  )
}

function NumField({ label, value, disabled, onCommit, min, max, step }: {
  label: string; value: number; disabled: boolean; onCommit: (v: number) => void; min?: number; max?: number; step?: number
}) {
  return (
    <label className="flex flex-col gap-1">
      <span className="text-[0.6875rem] font-medium text-muted-foreground">{label}</span>
      <StageNumber min={min} max={max} step={step} value={value} disabled={disabled} onCommit={onCommit} className="h-7 font-mono text-xs tabular-nums" />
    </label>
  )
}

export type PipelineStageCardProps = {
  stage: StageSpec; index: number; stageCount: number; minStages: number; planned: PlannedStageCache; runStage: StageRun | undefined
  hasActiveRun: boolean; runActive: boolean; runPending: boolean; estimated: boolean; pupModeItems: { value: string; label: string }[]
  onUpdate: (updater: (prev: StageSpec) => StageSpec) => void; onPullFromForm: () => void; onRerunFromStage: () => void
  onMoveEarlier: () => void; onMoveLater: () => void; onRemove: () => void
}

export function PipelineStageCard({
  stage, index, stageCount, minStages, planned, runStage, hasActiveRun, runActive, runPending, estimated, pupModeItems,
  onUpdate, onPullFromForm, onRerunFromStage, onMoveEarlier, onMoveLater, onRemove,
}: PipelineStageCardProps) {
  const { t, i18n } = useTranslation()
  const pupId = useId()
  const enabled = stage.enabled !== false
  const core = stage.core ?? {}
  const sampler = stage.scripts?.sampler ?? {}
  const thumbs = (planned.cached_outputs.length ? planned.cached_outputs : (runStage?.output_file_ids ?? [])).slice(0, 3)
  const stageTitle = t(STAGE_META[stage.kind].label)
  const badge = STATUS_BADGE[runStage?.status === "failed" ? "failed" : planned.decision]
  const setCore = (patch: Record<string, unknown>) => onUpdate((p) => ({ ...p, core: { ...p.core, ...patch } }))
  const setSteps = (steps: number) => onUpdate((p) => ({ ...p, scripts: { ...p.scripts, sampler: { ...p.scripts?.sampler, steps } } }))

  return (
    <li data-stage-index={index} data-stage-key={stageKey(stage)} data-cache-decision={planned.decision} className={cn("flex min-w-0 flex-1 flex-col gap-2 transition-opacity", panelClass(0), !enabled && "opacity-55")}>
      <div className="flex min-h-7 items-center gap-2">
        <span className="shrink-0 font-mono text-[0.6875rem] font-semibold text-muted-foreground tabular-nums">{String(index + 1).padStart(2, "0")}</span>
        <span className={cn("min-w-0 flex-1 truncate", panelTitleClass(0))} title={stageTitle}>{stageTitle}</span>
        <Switch checked={enabled} aria-label={t("Stage {{n}}: {{name}}", { n: index + 1, name: stageTitle })} onCheckedChange={(checked) => onUpdate((p) => ({ ...p, enabled: checked }))} />
      </div>

      <div className="flex items-center justify-between gap-2">
        <span className={cn("inline-flex items-center gap-1.5 text-xs", badge.cls)}>
          <span className={cn("size-1.5 shrink-0 rounded-full", badge.dot)} aria-hidden />
          {estimated ? <span>{t("Estimate")}</span> : null}
          <span>{t(badge.label)}</span>
        </span>
        {runStage?.status === "completed" || runStage?.status === "cached" ? (
          <CircleCheck className="size-3.5 shrink-0 text-success" aria-label={t("Stage completed")} />
        ) : runStage?.status === "failed" ? (
          <CircleX className="size-3.5 shrink-0 text-destructive" aria-label={t("Failed")} />
        ) : null}
      </div>

      {runStage?.status === "failed" && runStage.error ? <p className="text-xs text-destructive [overflow-wrap:anywhere]">{serverText(runStage.error, i18n.language)}</p> : null}

      <div className="flex flex-1 flex-col gap-2.5 text-xs">
        {thumbs.length ? (
          <div className="flex items-center gap-1.5">
            {thumbs.map((id) => <img key={id} src={api.thumbUrl(id, 96)} alt="" className="size-10 rounded-sm bg-checker object-cover ring-1 ring-border" />)}
          </div>
        ) : null}
        {stage.kind === "prompt_upsample" || stage.kind === "generate" ? (
          <label className="flex flex-col gap-1">
            <span className="text-[0.6875rem] font-medium text-muted-foreground">{t("Prompt")}</span>
            <Input value={String(core.prompt ?? "")} disabled={!enabled} onChange={(e) => setCore({ prompt: e.target.value })} className="h-7 text-xs" />
          </label>
        ) : null}
        {stage.kind === "prompt_upsample" ? (
          <div className="flex flex-col gap-1">
            <span id={pupId} className="text-[0.6875rem] font-medium text-muted-foreground">{t("PUP mode")}</span>
            <OptionSelect aria-labelledby={pupId} size="sm" options={pupModeItems} value={String(stage.config?.mode ?? "auto")} disabled={!enabled} onValueChange={(mode) => onUpdate((p) => ({ ...p, config: { ...p.config, mode } }))} />
          </div>
        ) : null}
        {stage.kind === "generate" ? (
          <div className="grid grid-cols-2 gap-2">
            <NumField label={t("Steps")} min={1} max={150} value={numOr(sampler.steps, 28)} disabled={!enabled} onCommit={setSteps} />
            <NumField label={t("CFG scale")} min={1} max={30} step={0.5} value={numOr(core.cfg_scale, 5)} disabled={!enabled} onCommit={(cfg_scale) => setCore({ cfg_scale })} />
          </div>
        ) : null}
        {stage.kind === "refine" ? (
          <div className="grid grid-cols-2 gap-2">
            <NumField label={t("Denoising strength")} min={0.05} max={1} step={0.05} value={numOr(core.denoising_strength, 0.35)} disabled={!enabled} onCommit={(denoising_strength) => setCore({ denoising_strength })} />
            <NumField label={t("Steps")} min={1} max={150} value={numOr(sampler.steps, 20)} disabled={!enabled} onCommit={setSteps} />
          </div>
        ) : null}
        {stage.kind === "finish" ? (
          <div className="grid grid-cols-2 gap-2">
            <NumField label={t("Upscale factor")} min={1} max={8} step={0.5} value={numOr(core.upscaling_resize, 2)} disabled={!enabled} onCommit={(upscaling_resize) => setCore({ upscaling_resize })} />
            <label className="flex flex-col gap-1">
              <span className="text-[0.6875rem] font-medium text-muted-foreground">{t("Upscaler")}</span>
              <Input value={String(core.upscaler_1 ?? "R-ESRGAN 4x+")} disabled={!enabled} onChange={(e) => setCore({ upscaler_1: e.target.value })} className="h-7 text-xs" />
            </label>
          </div>
        ) : null}
      </div>

      <div className="mt-auto flex flex-wrap items-center gap-1">
        {stage.kind !== "prompt_upsample" ? (
          <Button variant="ghost" size="sm" className="h-7 shrink-0 gap-1 px-1.5 text-xs text-muted-foreground hover:text-foreground" disabled={!enabled} onClick={onPullFromForm}>
            <ClipboardPaste className="size-3" aria-hidden />{t("Pull from form")}
          </Button>
        ) : null}
        {hasActiveRun ? (
          <Button variant="ghost" size="sm" className="h-7 shrink-0 gap-1 px-1.5 text-xs text-muted-foreground hover:text-foreground" disabled={!enabled || runPending || runActive} onClick={onRerunFromStage}>
            <RotateCw className="size-3" aria-hidden />{t("Re-run from stage {{n}}", { n: index + 1 })}
          </Button>
        ) : null}
        <div className="ml-auto flex shrink-0 items-center gap-0.5">
          <Button variant="ghost" size="icon-sm" className="size-7 shrink-0 text-muted-foreground hover:text-foreground" disabled={index === 0} data-move="earlier" aria-label={t("Move {{stage}} earlier", { stage: stageTitle })} onClick={onMoveEarlier}><ArrowUp className="size-3.5" /></Button>
          <Button variant="ghost" size="icon-sm" className="size-7 shrink-0 text-muted-foreground hover:text-foreground" disabled={index === stageCount - 1} data-move="later" aria-label={t("Move {{stage}} later", { stage: stageTitle })} onClick={onMoveLater}><ArrowDown className="size-3.5" /></Button>
          <Button variant="ghost" size="icon-sm" disabled={stageCount <= minStages} aria-label={t("Remove stage")} className="size-7 shrink-0 text-muted-foreground hover:text-destructive" onClick={onRemove}><Trash2 className="size-3.5" /></Button>
        </div>
      </div>
    </li>
  )
}
