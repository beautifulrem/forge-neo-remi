/**
 * Single stage card in {@link PipelineBuilder}: header/enable switch,
 * inline cache/run status, stage-kind parameter inputs, and stage actions.
 */
import { ArrowDown, ArrowUp, CheckCircle2, ClipboardPaste, RotateCw, Trash2, XCircle } from "@/components/icons"
import { type ComponentProps, useState } from "react"
import { useTranslation } from "react-i18next"
import { api } from "@/api/endpoints"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Switch } from "@/components/ui/switch"
import { serverText } from "@/features/errors/error-text"
import { cn } from "@/lib/utils"
import { panelClass, panelTitleClass } from "@/ui/layout/panel"
import { type PlannedStageCache, STAGE_META } from "./cache-hash"
import { stageKey } from "./draft-store"
import type { StageRun, StageSpec } from "./types"

function numOr(value: unknown, fallback: number): number {
  if (value === null || value === undefined || (typeof value === "string" && value.trim() === "")) return fallback
  const n = Number(value)
  return Number.isFinite(n) ? n : fallback
}

function stepNumber(index: number): string {
  return String(index + 1).padStart(2, "0")
}

/**
 * A number field of a stage card: keeps what is typed (an emptied field is not
 * the default yet) and commits each valid number; leaving it invalid restores
 * the stage's value.
 */
function StageNumber({ value, onCommit, ...props }: Omit<ComponentProps<typeof Input>, "value" | "onChange" | "type"> & { value: number; onCommit: (value: number) => void }) {
  const [text, setText] = useState(String(value))
  const [shown, setShown] = useState(value)
  if (value !== shown) {
    // changed elsewhere (a template, a moved stage): show it
    setShown(value)
    setText(String(value))
  }
  return (
    <Input
      {...props}
      type="number"
      value={text}
      onChange={(event) => {
        const next = event.target.value
        setText(next)
        const n = next.trim() === "" ? Number.NaN : Number(next)
        if (Number.isFinite(n)) {
          setShown(n)
          onCommit(n)
        }
      }}
      onBlur={(event) => {
        const n = text.trim() === "" ? Number.NaN : Number(text)
        if (!Number.isFinite(n)) setText(String(value))
        props.onBlur?.(event)
      }}
    />
  )
}

export type PipelineStageCardProps = {
  stage: StageSpec
  index: number
  stageCount: number
  minStages: number
  planned: PlannedStageCache
  runStage: StageRun | undefined
  hasActiveRun: boolean
  runPending: boolean
  pupModeItems: { value: string; label: string }[]
  onUpdate: (updater: (prev: StageSpec) => StageSpec) => void
  onPullFromForm: () => void
  onRerunFromStage: () => void
  onMoveEarlier: () => void
  onMoveLater: () => void
  onRemove: () => void
}

export function PipelineStageCard({
  stage,
  index,
  stageCount,
  minStages,
  planned,
  runStage,
  hasActiveRun,
  runPending,
  pupModeItems,
  onUpdate,
  onPullFromForm,
  onRerunFromStage,
  onMoveEarlier,
  onMoveLater,
  onRemove,
}: PipelineStageCardProps) {
  const { t, i18n } = useTranslation()
  const enabled = stage.enabled !== false
  const core = stage.core ?? {}
  const sampler = stage.scripts?.sampler ?? {}
  const thumbs = (planned.cached_outputs.length > 0 ? planned.cached_outputs : (runStage?.output_file_ids ?? [])).slice(0, 3)

  return (
    <li
      data-stage-index={index}
      data-stage-key={stageKey(stage)}
      data-cache-decision={planned.decision}
      className={cn(
        // an inspector panel, not a card: a hairline above, no box or fill
        "flex min-w-0 flex-1 flex-col gap-2 transition-opacity",
        panelClass(0),
        !enabled && "opacity-55",
      )}
    >
      {/* Stage header */}
      <div className="flex min-h-7 items-center gap-2">
        <span className="shrink-0 font-mono text-[0.6875rem] font-semibold text-muted-foreground tabular-nums">{stepNumber(index)}</span>
        <span className={cn("min-w-0 flex-1 truncate", panelTitleClass(0))} title={t(STAGE_META[stage.kind].label)}>
          {t(STAGE_META[stage.kind].label)}
        </span>
        <Switch
          checked={enabled}
          aria-label={t("Stage {{n}}: {{name}}", { n: index + 1, name: t(STAGE_META[stage.kind].label) })}
          onCheckedChange={(checked) => onUpdate((prev) => ({ ...prev, enabled: checked }))}
        />
      </div>

      {/* Whisper-quiet inline cache/execution status */}
      <div className="flex items-center justify-between gap-2">
        {runStage?.status === "failed" ? (
          <span className="inline-flex items-center gap-1.5 text-xs font-medium text-destructive">
            <span className="size-1.5 shrink-0 rounded-full bg-destructive" aria-hidden />
            {t("Failed")}
          </span>
        ) : planned.decision === "cached" ? (
          <span className="inline-flex items-center gap-1.5 text-xs font-medium text-success">
            <span className="size-1.5 shrink-0 rounded-full bg-success" aria-hidden />
            {t("Reused from cached output")}
          </span>
        ) : planned.decision === "execute" ? (
          <span className="inline-flex items-center gap-1.5 text-xs text-muted-foreground">
            <span className="size-1.5 shrink-0 rounded-full bg-primary" aria-hidden />
            {t("Will execute")}
          </span>
        ) : (
          <span className="inline-flex items-center gap-1.5 text-xs text-muted-foreground">
            <span className="size-1.5 shrink-0 rounded-full bg-muted-foreground/45" aria-hidden />
            {t("Stage skipped")}
          </span>
        )}

        {runStage?.status === "completed" || runStage?.status === "cached" ? (
          <CheckCircle2 className="size-3.5 shrink-0 text-success" aria-label={t("Stage completed")} />
        ) : runStage?.status === "failed" ? (
          <XCircle className="size-3.5 shrink-0 text-destructive" aria-label={t("Failed")} />
        ) : null}
      </div>

      {runStage?.status === "failed" && runStage.error ? (
        <p className="text-xs text-destructive [overflow-wrap:anywhere]">{serverText(runStage.error, i18n.language)}</p>
      ) : null}

      {/* Stage parameters & cached preview */}
      <div className="flex flex-1 flex-col gap-2.5 text-xs">
        {thumbs.length > 0 ? (
          <div className="flex items-center gap-1.5">
            {thumbs.map((fileId) => (
              <img key={fileId} src={api.thumbUrl(fileId, 96)} alt="" className="size-10 rounded-sm bg-checker object-cover ring-1 ring-border" />
            ))}
          </div>
        ) : null}

        {stage.kind === "prompt_upsample" || stage.kind === "generate" ? (
          <label className="flex flex-col gap-1">
            <span className="text-[0.6875rem] font-medium text-muted-foreground">{t("Prompt")}</span>
            <Input
              value={String(core.prompt ?? "")}
              disabled={!enabled}
              onChange={(event) => onUpdate((prev) => ({ ...prev, core: { ...prev.core, prompt: event.target.value } }))}
              className="h-7 text-xs"
            />
          </label>
        ) : null}

        {stage.kind === "prompt_upsample" ? (
          <label className="flex flex-col gap-1">
            <span className="text-[0.6875rem] font-medium text-muted-foreground">{t("PUP mode")}</span>
            <Select
              items={pupModeItems}
              value={String(stage.config?.mode ?? "auto")}
              disabled={!enabled}
              onValueChange={(value) => value && onUpdate((prev) => ({ ...prev, config: { ...prev.config, mode: value } }))}
            >
              <SelectTrigger size="sm">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {pupModeItems.map((item) => (
                  <SelectItem key={item.value} value={item.value}>
                    {item.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </label>
        ) : null}

        {stage.kind === "generate" ? (
          <div className="grid grid-cols-2 gap-2">
            <label className="flex flex-col gap-1">
              <span className="text-[0.6875rem] font-medium text-muted-foreground">{t("Steps")}</span>
              <StageNumber
                min={1}
                max={150}
                value={numOr(sampler.steps, 28)}
                disabled={!enabled}
                onCommit={(value) =>
                  onUpdate((prev) => ({
                    ...prev,
                    scripts: { ...prev.scripts, sampler: { ...prev.scripts?.sampler, steps: value } },
                  }))
                }
                className="h-7 font-mono text-xs tabular-nums"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[0.6875rem] font-medium text-muted-foreground">{t("CFG scale")}</span>
              <StageNumber
                min={1}
                max={30}
                step={0.5}
                value={numOr(core.cfg_scale, 5)}
                disabled={!enabled}
                onCommit={(value) => onUpdate((prev) => ({ ...prev, core: { ...prev.core, cfg_scale: value } }))}
                className="h-7 font-mono text-xs tabular-nums"
              />
            </label>
          </div>
        ) : null}

        {stage.kind === "refine" ? (
          <div className="grid grid-cols-2 gap-2">
            <label className="flex flex-col gap-1">
              <span className="text-[0.6875rem] font-medium text-muted-foreground">{t("Denoising strength")}</span>
              <StageNumber
                min={0.05}
                max={1}
                step={0.05}
                value={numOr(core.denoising_strength, 0.35)}
                disabled={!enabled}
                onCommit={(value) => onUpdate((prev) => ({ ...prev, core: { ...prev.core, denoising_strength: value } }))}
                className="h-7 font-mono text-xs tabular-nums"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[0.6875rem] font-medium text-muted-foreground">{t("Steps")}</span>
              <StageNumber
                min={1}
                max={150}
                value={numOr(sampler.steps, 20)}
                disabled={!enabled}
                onCommit={(value) =>
                  onUpdate((prev) => ({
                    ...prev,
                    scripts: { ...prev.scripts, sampler: { ...prev.scripts?.sampler, steps: value } },
                  }))
                }
                className="h-7 font-mono text-xs tabular-nums"
              />
            </label>
          </div>
        ) : null}

        {stage.kind === "finish" ? (
          <div className="grid grid-cols-2 gap-2">
            <label className="flex flex-col gap-1">
              <span className="text-[0.6875rem] font-medium text-muted-foreground">{t("Upscale factor")}</span>
              <StageNumber
                min={1}
                max={8}
                step={0.5}
                value={numOr(core.upscaling_resize, 2)}
                disabled={!enabled}
                onCommit={(value) => onUpdate((prev) => ({ ...prev, core: { ...prev.core, upscaling_resize: value } }))}
                className="h-7 font-mono text-xs tabular-nums"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[0.6875rem] font-medium text-muted-foreground">{t("Upscaler")}</span>
              <Input
                value={String(core.upscaler_1 ?? "R-ESRGAN 4x+")}
                disabled={!enabled}
                onChange={(event) => onUpdate((prev) => ({ ...prev, core: { ...prev.core, upscaler_1: event.target.value } }))}
                className="h-7 text-xs"
              />
            </label>
          </div>
        ) : null}
      </div>

      {/* Stage actions */}
      <div className="mt-auto flex flex-wrap items-center gap-1">
        {stage.kind !== "prompt_upsample" ? (
          <Button variant="ghost" size="sm" className="h-7 shrink-0 gap-1 px-1.5 text-xs text-muted-foreground hover:text-foreground" disabled={!enabled} onClick={onPullFromForm}>
            <ClipboardPaste className="size-3" aria-hidden />
            {t("Pull from form")}
          </Button>
        ) : null}
        {hasActiveRun ? (
          <Button
            variant="ghost"
            size="sm"
            className="h-7 shrink-0 gap-1 px-1.5 text-xs text-muted-foreground hover:text-foreground"
            disabled={!enabled || runPending}
            onClick={onRerunFromStage}
          >
            <RotateCw className="size-3" aria-hidden />
            {t("Re-run from stage {{n}}", { n: index + 1 })}
          </Button>
        ) : null}
        <div className="ml-auto flex shrink-0 items-center gap-0.5">
          <Button
            variant="ghost"
            size="icon-sm"
            className="size-7 shrink-0 text-muted-foreground hover:text-foreground"
            disabled={index === 0}
            data-move="earlier"
            aria-label={t("Move {{stage}} earlier", { stage: t(STAGE_META[stage.kind].label) })}
            onClick={onMoveEarlier}
          >
            <ArrowUp className="size-3.5" />
          </Button>
          <Button
            variant="ghost"
            size="icon-sm"
            className="size-7 shrink-0 text-muted-foreground hover:text-foreground"
            disabled={index === stageCount - 1}
            data-move="later"
            aria-label={t("Move {{stage}} later", { stage: t(STAGE_META[stage.kind].label) })}
            onClick={onMoveLater}
          >
            <ArrowDown className="size-3.5" />
          </Button>
          <Button
            variant="ghost"
            size="icon-sm"
            disabled={stageCount <= minStages}
            aria-label={t("Remove stage")}
            className="size-7 shrink-0 text-muted-foreground hover:text-destructive"
            onClick={onRemove}
          >
            <Trash2 className="size-3.5" />
          </Button>
        </div>
      </div>
    </li>
  )
}
