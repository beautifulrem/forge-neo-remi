/** `stage-timeline`: interactive stage-scheduled LoRA timing bar, template bar, and ratio controls. */
import { useState } from "react"
import { useTranslation } from "react-i18next"
import { CircleHelp, Copy, Library } from "@/components/icons"
import { Segmented } from "@/components/Segmented"
import { Button } from "@/components/ui/button"
import { NumberField } from "@/components/ui/number-field"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { Switch } from "@/components/ui/switch"
import { copyWithToast } from "@/features/gallery/files"
import { labelId } from "@/ui/a11y"
import type { WidgetProps } from "@/ui/widgets"
import { useFirstNumber, useOwnerOutput, useShift, useSibling } from "../_anima/params"
import { flowSigma, fmt, type StageKind, type Window } from "../_anima/schedule"
import { registerWidgetCatalogs } from "../_lib/i18n"
import { type Curve, factorAt, resolve, type Stage, type Template, type Timing, timingOf } from "./model"
import { TemplateEditor } from "./TemplateEditor"
import { Timeline } from "./Timeline"

const NS = registerWidgetCatalogs("stage-timeline", import.meta.glob("./locales/*.json", { eager: true, import: "default" }))
const round4 = (v: number) => Number(v.toFixed(4))

type Props = {
  panel?: string
  template_param?: string
  shift?: string[]
  steps?: string[]
  strength_max?: number
  curves?: Curve[]
  stages?: Stage[]
  builder?: { value: string; label: string; stage: string; mode: string }[]
  templates?: Record<string, Template>
}

export default function StageTimeline({ value, onChange, props, disabled, id, label }: WidgetProps<Timing | null, Props>) {
  const { t: tw } = useTranslation(NS)
  const curves = props.curves ?? []
  const stages = props.stages ?? []
  const timing = timingOf(value, curves[0]?.value ?? "")
  const shift = useShift(props.shift)
  const steps = Math.round(useFirstNumber(props.steps, 20, (v) => v >= 1))
  const templateName = useSibling<string>(props.template_param) ?? ""
  const templates = useOwnerOutput<Record<string, Template>>("templates") ?? props.templates ?? {}
  const template = templates[templateName]
  const resolved = resolve(timing, template, shift, stages, curves)
  const [axis, setAxis] = useState<"progress" | "steps" | "sigma">("progress")
  const [editor, setEditor] = useState(false)

  const stageLabel = (kind: StageKind) => tw(stages.find((s) => s.kind === kind)?.label ?? kind)
  const stageName = (stage: string) => tw(stages.find((s) => s.value === stage)?.label ?? stage)
  const tick = (at: number) => (axis === "steps" ? tw("step {{step}}", { step: Math.round(at * Math.max(steps - 1, 0)) + 1 }) : axis === "sigma" ? `σ ${fmt(flowSigma(at, shift))}` : fmt(at))
  const partsRun = resolved.parts.length > 0
  const bans = partsRun ? resolved.parts.filter((p) => p.mode === "ban").map((p) => p.window) : resolved.banWindow ? [resolved.window] : []
  const set = (patch: Partial<Timing>) => onChange({ ...timing, ...patch })
  const setWindow = (next: Window) => onChange({ ...timing, auto: false, start: round4(next.start), end: round4(next.end), peak: round4(next.peak) })
  const toggleAuto = (auto: boolean) =>
    auto ? set({ auto }) : onChange({ ...timing, auto, start: round4(resolved.window.start), end: round4(resolved.window.end), peak: round4(resolved.window.peak) })
  const parts = template?.parts ?? []

  return (
    <div id={id} tabIndex={-1} className="flex flex-col gap-2 outline-none" role="group" aria-labelledby={label ? labelId(id) : undefined} aria-label={label ? undefined : tw("Stage timing")}>
      <div className="flex flex-wrap items-center gap-1.5 text-xs">
        <span className="text-muted-foreground">{tw("Template")}</span>
        <span className="max-w-60 truncate font-medium" title={templateName}>{template ? tw(template.label) : templateName || "—"}</span>
        <Button variant="ghost" size="icon-xs" aria-label={tw("Copy the template name")} title={tw("Copy the template name")} disabled={!templateName} onClick={() => void copyWithToast(templateName, tw("Copied {{name}}", { name: templateName }), tw("Could not copy to the clipboard"))}>
          <Copy />
        </Button>
        <Popover>
          <PopoverTrigger render={<Button variant="ghost" size="icon-xs" aria-label={tw("About this template")} title={tw("About this template")} />}><CircleHelp /></PopoverTrigger>
          <PopoverContent aria-label={tw("About this template")} className="w-80 text-xs">
            <p className="font-medium">{template ? tw(template.label) : templateName}</p>
            {parts.length ? (
              <ul className="mt-1 flex flex-col gap-1">
                {parts.map((part, i) => {
                  const w = resolved.parts[i]?.window
                  return (
                    <li key={i}>
                      {tw("{{stage}}: {{action}}", { stage: stageName(part.stage), action: part.mode === "ban" ? tw("Block") : tw("Apply") })}
                      {w ? ` · ${fmt(w.start)}–${fmt(w.end)}` : null}
                      {part.mode === "ban" ? ` · ${tw("0 in window")}` : ` · ${tw("strength {{strength}}", { strength: fmt(part.strength) })}`}
                    </li>
                  )
                })}
              </ul>
            ) : (
              <p className="mt-1">{tw("No parts: the panel's window applies, on the {{stage}} window with auto timing.", { stage: stageName(template?.stage ?? "") })}</p>
            )}
            <ul className="mt-2 list-disc pl-4 text-muted-foreground">
              <li>{tw("Apply: the LoRA is active only in that stage. Block: it is 0 in that stage.")}</li>
              <li>{tw("Auto timing moves every window with the Shift ({{shift}} now).", { shift: fmt(shift) })}</li>
              <li>{tw("Start and end are sampling progress (0-1); the peak is where the curve is strongest; the stage strength multiplies the LoRA strength.")}</li>
              <li>{tw("Per-LoRA template lines name templates exactly: copy a name with the copy button.")}</li>
            </ul>
          </PopoverContent>
        </Popover>
        <Button variant="outline" size="xs" disabled={disabled} onClick={() => setEditor(true)}><Library />{tw("Templates…")}</Button>
        <span className="ml-auto text-muted-foreground tabular-nums">{tw("Shift {{shift}}", { shift: fmt(shift) })}</span>
        <Segmented size="sm" aria-label={tw("Timeline axis")} options={[{ value: "progress", label: tw("Progress") }, { value: "steps", label: tw("Steps") }, { value: "sigma", label: tw("Sigma") }]} value={axis} onValueChange={setAxis} />
      </div>
      <Timeline
        shift={shift}
        stageLabels={{ composition: stageLabel("composition"), character: stageLabel("character"), style: stageLabel("style") }}
        factor={(x) => factorAt(resolved, x, curves)}
        bans={bans}
        window={resolved.window}
        editable={!partsRun}
        disabled={disabled}
        handleLabels={{ start: tw("Start ratio"), peak: tw("Peak ratio"), end: tw("End ratio") }}
        onWindow={setWindow}
        tick={tick}
        summary={tw("Strength over sampling: window {{start}}-{{end}}, peak {{peak}}, strength {{strength}}, Shift {{shift}}", { start: fmt(resolved.window.start), end: fmt(resolved.window.end), peak: fmt(resolved.window.peak), strength: fmt(resolved.strength), shift: fmt(shift) })}
      />
      {partsRun ? <p className="text-xs text-muted-foreground">{tw("Auto timing runs the template's parts, each on its stage window and with its own curve.")}</p> : null}
      {resolved.banWindow ? <p className="text-xs text-muted-foreground">{tw("This template only blocks stages: the window blocks the LoRA.")}</p> : null}
      <div className="flex flex-wrap items-end gap-3">
        <label className="flex items-center gap-2 text-sm">
          <Switch checked={timing.auto} disabled={disabled} onCheckedChange={toggleAuto} />
          {tw("Auto timing from Shift")}
        </label>
        {(["start", "end", "peak"] as const).map((key) => (
          <Ratio key={key} label={key === "start" ? tw("Start ratio") : key === "end" ? tw("End ratio") : tw("Peak ratio")} value={resolved.window[key]} disabled={disabled || timing.auto} onCommit={(next) => setWindow({ ...resolved.window, [key]: next })} />
        ))}
        <Ratio label={tw("Stage strength multiplier")} value={timing.strength} max={props.strength_max ?? 2} disabled={disabled} onCommit={(strength) => set({ strength })} />
        <label className="flex flex-col gap-1 text-xs text-muted-foreground">
          {tw("Strength curve")}
          <select className="h-7 rounded-sm border border-transparent bg-field px-2 pr-7 text-sm text-foreground outline-none hover:bg-field-hover focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-focus-ring disabled:opacity-50" value={timing.curve} disabled={disabled || partsRun} onChange={(e) => set({ curve: e.target.value })}>
            {curves.map((c) => <option key={c.value} value={c.value}>{tw(c.label)}</option>)}
          </select>
        </label>
      </div>
      <TemplateEditor open={editor} onOpenChange={setEditor} panel={props.panel ?? "base"} templateName={templateName} templates={templates} builder={props.builder ?? []} shift={shift} stages={stages} curves={curves} />
    </div>
  )
}

function Ratio({ label, value, max = 1, disabled, onCommit }: { label: string; value: number; max?: number; disabled?: boolean; onCommit: (v: number) => void }) {
  return (
    <label className="flex flex-col gap-1 text-xs text-muted-foreground">
      {label}
      <NumberField aria-label={label} size="sm" steppers={false} className="w-20" inputClassName="text-right" value={round4(value)} min={0} max={max} step={0.01} format={{ maximumFractionDigits: 4, useGrouping: false }} disabled={disabled} onValueCommitted={(n) => n !== null && Number.isFinite(n) && onCommit(Math.min(Math.max(n, 0), max))} />
    </label>
  )
}
