/** `block-weight-grid`: visual bar-chart / slider / text editor for Anima LoRA block, layer, and module weights. */
import { useState } from "react"
import { useTranslation } from "react-i18next"
import { Segmented } from "@/components/Segmented"
import { Button } from "@/components/ui/button"
import { NumberField } from "@/components/ui/number-field"
import { Slider } from "@/components/ui/slider"
import { Textarea } from "@/components/ui/textarea"
import { labelId } from "@/ui/a11y"
import type { WidgetProps } from "@/ui/widgets"
import { registerWidgetCatalogs } from "../_lib/i18n"
import { WeightChart } from "./WeightChart"
import { formatWeight, gridOf, type LayerWeights, parseLayerWeights, parseModuleWeights, serializeLayout, serializeModuleWeights } from "./weights"

const NS = registerWidgetCatalogs("block-weight-grid", import.meta.glob("./locales/*.json", { eager: true, import: "default" }))
const MODULES = ["self_attn", "cross_attn", "mlp", "adaln"]
const BAND_SWATCH = ["bg-chart-2", "bg-chart-5", "bg-chart-3", "bg-chart-4"]

type Props = {
  mode?: "blocks" | "layers" | "modules"
  layouts?: number[]
  mappings?: Record<string, number[]>
  bands?: { label: string; start: number; end: number }[]
  presets?: { label: string; value: string }[]
  count?: number
  modules?: string[]
  placeholder?: string
  minimum?: number
  maximum?: number
  step?: number
}

const layoutFor = (indexes: Iterable<number>, layouts: readonly number[]) => {
  const deepest = Math.max(-1, ...indexes)
  return layouts.find((s) => deepest < s) ?? layouts.at(-1) ?? 28
}
const rangeOf = (props: Props, values: readonly number[]): [number, number] => [Math.min(props.minimum ?? 0, ...values), Math.max(props.maximum ?? 2, ...values)]

function entriesFrom(parsed: LayerWeights, start: number): string[] {
  const idxs = [...parsed.values.keys()].filter((i) => i >= start).sort((a, b) => a - b)
  const runs: string[] = []
  for (let i = 0; i < idxs.length; ) {
    const v = parsed.values.get(idxs[i]!)!
    let j = i
    while (j + 1 < idxs.length && idxs[j + 1] === idxs[j]! + 1 && parsed.values.get(idxs[j + 1]!) === v) j++
    runs.push(`${i === j ? idxs[i] : `${idxs[i]}-${idxs[j]}`}=${formatWeight(v)}`)
    i = j + 1
  }
  return runs
}

function Notes({ kept, ignored }: { kept: string[]; ignored: string[] }) {
  const { t: tw } = useTranslation(NS)
  return (
    <>
      {kept.length ? <p className="text-xs text-muted-foreground" role="note">{tw("Not shown in the grid (a run applies them; editing the grid keeps them): {{entries}}", { entries: kept.join(", ") })}</p> : null}
      {ignored.length ? <p className="text-xs text-warning" role="note">{tw("Not valid weights (a run ignores them; editing the grid drops them): {{entries}}", { entries: ignored.join(", ") })}</p> : null}
    </>
  )
}

function WeightInput({ label, value, step, disabled, onCommit, band }: { label: string; value: number | null; step: number; disabled: boolean; onCommit: (v: number) => void; band?: number }) {
  return (
    <label className="flex flex-col gap-1 text-xs text-muted-foreground">
      <span className="inline-flex items-center gap-1.5">
        {band !== undefined ? <span aria-hidden className={`size-2 rounded-full ${BAND_SWATCH[band % BAND_SWATCH.length]}`} /> : null}
        {label}
      </span>
      <NumberField aria-label={label} size="sm" steppers={false} className="w-20" inputClassName="text-right" value={value} step={step} format={{ maximumFractionDigits: 4, useGrouping: false }} disabled={disabled} onValueCommitted={(n) => n !== null && Number.isFinite(n) && onCommit(n)} />
    </label>
  )
}

export default function BlockWeightGrid({ value, onChange, props, disabled, id, label }: WidgetProps<string | null, Props>) {
  const { t: tw } = useTranslation(NS)
  const [view, setView] = useState<"grid" | "text">("grid")
  const text = typeof value === "string" ? value : ""
  const mode = props.mode ?? "blocks"

  return (
    <div className="flex flex-col gap-2" role="group" aria-labelledby={label ? labelId(id) : undefined} aria-label={label ? undefined : tw("Weights")}>
      <div className="flex flex-wrap items-center gap-2">
        <Segmented size="sm" aria-label={tw("Edit as")} options={[{ value: "grid", label: tw("Grid") }, { value: "text", label: tw("Text") }]} value={view} onValueChange={setView} />
        {props.presets?.length && view === "grid" ? (
          <div className="flex flex-wrap items-center gap-1" role="group" aria-label={tw("Presets")}>
            {props.presets.map((p) => (
              <Button key={p.label} variant="outline" size="xs" disabled={disabled} onClick={() => onChange(p.value)} title={p.value}>{tw(p.label)}</Button>
            ))}
          </div>
        ) : null}
      </div>
      {view === "text" ? (
        <Textarea id={id} value={text} rows={mode === "modules" ? 4 : 3} spellCheck={false} className="font-mono text-xs" placeholder={props.placeholder ? tw(props.placeholder) : undefined} disabled={disabled} onChange={(e) => onChange(e.target.value)} />
      ) : mode === "modules" ? (
        <ModuleGrid id={id} text={text} onChange={onChange} props={props} disabled={disabled} />
      ) : (
        <LayerGrid id={id} text={text} onChange={onChange} props={props} disabled={disabled} />
      )}
    </div>
  )
}

type GridProps = { id: string; text: string; onChange: (text: string) => void; props: Props; disabled: boolean }

function LayerGrid({ id, text, onChange, props, disabled }: GridProps) {
  const { t: tw } = useTranslation(NS)
  const blocks = (props.mode ?? "blocks") === "blocks"
  const parsed = parseLayerWeights(text)
  const layouts = blocks ? (props.layouts?.length ? props.layouts : [28]) : [props.count ?? 28]
  const [chosen, setChosen] = useState<number | null>(null)
  const layout = chosen ?? layoutFor(parsed.values.keys(), layouts)
  const weights = gridOf(parsed, layout)
  const [selected, setSelected] = useState(0)
  const at = Math.min(selected, layout - 1)
  const mapping = blocks && layout !== 28 ? props.mappings?.[String(layout)] : undefined
  const bands = blocks ? (props.bands ?? []) : []
  const bandOf = (i: number) => {
    const src = mapping?.[i] ?? i
    return bands.findIndex((b) => src >= b.start && src <= b.end)
  }
  const [min, max] = rangeOf(props, [...weights, parsed.fallback])
  const step = props.step ?? 0.05
  const commit = (next: readonly number[], fallback = parsed.fallback) => onChange(serializeLayout(parsed, next, fallback, !blocks))
  const itemLabel = (index: number) => (blocks ? tw("Block {{index}}", { index }) : tw("Layer {{index}}", { index }))

  return (
    <div className="flex flex-col gap-2">
      {blocks && layouts.length > 1 ? (
        <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
          <span id={`${id}-layout`}>{tw("LoRA depth")}</span>
          <Segmented size="sm" aria-labelledby={`${id}-layout`} options={layouts.map((size) => ({ value: size, label: tw("{{size}} blocks", { size }) }))} value={layout} onValueChange={setChosen} />
          {mapping ? <span>{tw("Inserted copies are marked; a 28-block LoRA applies each weight to its copies too.")}</span> : null}
        </div>
      ) : null}
      <WeightChart id={id} weights={weights} min={min} max={max} step={step} disabled={disabled} selected={at} onSelect={setSelected} onCommit={commit} bandOf={bandOf} copyOf={(i) => (mapping && i > 0 && mapping[i] === mapping[i - 1] ? mapping[i]! : null)} itemLabel={itemLabel} />
      <div className="flex flex-wrap items-end gap-3">
        <WeightInput label={itemLabel(at)} value={weights[at] ?? parsed.fallback} step={step} disabled={disabled} onCommit={(next) => commit(weights.map((w, i) => (i === at ? next : w)))} />
        <WeightInput label={tw("All others")} value={parsed.fallback} step={step} disabled={disabled} onCommit={(next) => commit(weights.map((w) => (w === parsed.fallback ? next : w)), next)} />
        {bands.map((band, b) => {
          const members = weights.flatMap((_, i) => (bandOf(i) === b ? [i] : []))
          const shared = members.every((i) => weights[i] === weights[members[0]!]) ? weights[members[0]!] : undefined
          return (
            <WeightInput
              key={band.label}
              label={tw("{{band}} ({{start}}-{{end}})", { band: tw(band.label), start: band.start, end: band.end })}
              value={shared ?? null}
              step={step}
              disabled={disabled || !members.length}
              onCommit={(next) => commit(weights.map((w, i) => (bandOf(i) === b ? next : w)))}
              band={b}
            />
          )
        })}
      </div>
      <Notes kept={entriesFrom(parsed, layout)} ignored={parsed.ignored} />
    </div>
  )
}

function ModuleGrid({ id, text, onChange, props, disabled }: GridProps) {
  const { t: tw } = useTranslation(NS)
  const modules = props.modules?.length ? props.modules : MODULES
  const parsed = parseModuleWeights(text, modules)
  const [min, max] = rangeOf(props, Object.values(parsed.values))
  const step = props.step ?? 0.05
  const set = (m: string, next: number) => onChange(serializeModuleWeights({ values: { ...parsed.values, [m]: next }, written: [...parsed.written, m], kept: parsed.kept }, modules))

  return (
    <div id={id} className="flex flex-col gap-2">
      <div className="grid grid-cols-[minmax(6rem,auto)_1fr_auto] items-center gap-x-3 gap-y-2">
        {modules.map((m) => {
          const val = parsed.values[m] ?? 1
          return (
            <div key={m} className="contents">
              <code className="text-xs">{m}</code>
              <Slider value={val} min={min} max={max} step={step} disabled={disabled} getAriaLabel={() => m} onValueChange={(n) => set(m, Array.isArray(n) ? n[0]! : n)} />
              <NumberField aria-label={m} size="sm" steppers={false} className="w-20" inputClassName="text-right" value={val} step={step} format={{ maximumFractionDigits: 4, useGrouping: false }} disabled={disabled} onValueCommitted={(n) => n !== null && Number.isFinite(n) && set(m, n)} />
            </div>
          )
        })}
      </div>
      <Notes kept={parsed.kept} ignored={parsed.ignored} />
      <p className="text-xs text-muted-foreground">{tw("A module weight multiplies the block weight of every block.")}</p>
    </div>
  )
}
