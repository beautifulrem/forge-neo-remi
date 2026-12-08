import { useId, useState } from "react"
import { NumberField } from "@/components/ui/number-field"
import { Slider as SliderControl } from "@/components/ui/slider"
import { Field, ParamField } from "../Field"
import { useFieldParam } from "../hooks"
import type { SliderNode } from "../schema"
import { clamp, coerceNumber, snapToStep, stepDecimals } from "../values"

export type SliderFieldProps = {
  label: string
  info?: string
  value: number
  minimum: number
  maximum: number
  step: number
  onCommit: (value: number) => void
  disabled?: boolean
}

const firstVal = (next: number | readonly number[]) => (Array.isArray(next) ? next[0]! : (next as number))

function SliderNumber({
  id, value, min, max, step, decimals, disabled, ariaLabel, ariaDescribedBy, ariaInvalid, onChange, onCommitted,
}: {
  id: string; value: number; min: number; max: number; step: number; decimals: number; disabled?: boolean
  ariaLabel?: string; ariaDescribedBy?: string; ariaInvalid?: boolean
  onChange: (next: number) => void; onCommitted?: (next: number) => void
}) {
  return (
    <NumberField
      id={id}
      aria-label={ariaLabel}
      aria-describedby={ariaDescribedBy}
      aria-invalid={ariaInvalid}
      size="sm"
      steppers={false}
      className="w-[4.75rem]"
      inputClassName="text-right"
      value={value}
      min={min}
      max={max}
      step={step}
      format={{ maximumFractionDigits: Math.max(decimals, 0), useGrouping: false }}
      onValueChange={(next) => next !== null && onChange(next)}
      onValueCommitted={onCommitted ? (next) => next !== null && onCommitted(next) : undefined}
      disabled={disabled}
    />
  )
}

/** Labelled slider with numeric box; dragged values stay local until release (`onCommit`). */
export function SliderField({ label, info, value, minimum, maximum, step, onCommit, disabled }: SliderFieldProps) {
  const id = useId()
  const [dragged, setDragged] = useState<{ from: number; to: number } | null>(null)
  const shown = dragged !== null && dragged.from === value ? dragged.to : value
  const thumb = (next: number | readonly number[]) => snapToStep(firstVal(next), step, minimum)
  const commit = (raw: number) => {
    if (!Number.isFinite(raw)) return
    const next = clamp(raw, minimum, maximum)
    if (next !== value) onCommit(next)
  }
  return (
    <Field
      id={id}
      label={label}
      info={info}
      disabled={disabled}
      trailing={<SliderNumber id={id} value={shown} min={minimum} max={maximum} step={step} decimals={stepDecimals(step)} disabled={disabled} onChange={commit} />}
    >
      <SliderControl
        getAriaLabel={() => label}
        value={clamp(shown, minimum, maximum)}
        min={minimum}
        max={maximum}
        step={step}
        onValueChange={(next) => setDragged({ from: value, to: clamp(thumb(next), minimum, maximum) })}
        onValueCommitted={(next) => { setDragged(null); commit(thumb(next)) }}
        disabled={disabled}
        className="flex h-8 items-center"
      />
    </Field>
  )
}

/** Slider with a numeric box in the label row; both edit the same value. */
export function Slider({ node }: { node: SliderNode }) {
  const field = useFieldParam<number>(node)
  const { id, param, label, fallbackName, disabled } = field
  const min = param.override.minimum ?? node.minimum
  const max = param.override.maximum ?? node.maximum
  const step = param.override.step ?? node.step
  const integer = node.integer ?? false
  const value = typeof param.value === "number" ? param.value : Number(param.defaultValue ?? min)
  const snapsTyped = integer && typeof step === "number" && step > 1
  const commit = (raw: number) => {
    if (!Number.isFinite(raw)) return
    const next = coerceNumber(node, raw, { minimum: min, maximum: max })
    if (next !== value) param.setValue(next)
  }
  return (
    <ParamField
      field={field}
      trailing={
        <SliderNumber
          id={id}
          ariaLabel={label ? undefined : fallbackName}
          ariaDescribedBy={field.describedBy}
          ariaInvalid={Boolean(param.error)}
          value={value}
          min={min}
          max={max}
          step={step}
          decimals={integer ? 0 : stepDecimals(step)}
          disabled={disabled}
          onChange={commit}
          onCommitted={snapsTyped ? (next) => commit(snapToStep(next, step)) : undefined}
        />
      }
    >
      <SliderControl
        getAriaLabel={() => label || fallbackName}
        value={value}
        min={min}
        max={max}
        step={step}
        onValueChange={(next) => commit(snapToStep(firstVal(next), step, min))}
        disabled={disabled}
        className="flex h-8 items-center"
      />
    </ParamField>
  )
}
