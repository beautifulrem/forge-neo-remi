import { NumberField } from "@/components/ui/number-field"
import { Slider as SliderControl } from "@/components/ui/slider"
import { ParamField } from "../Field"
import { useFieldParam } from "../hooks"
import type { SliderNode } from "../schema"
import { coerceNumber, snapToStep, stepDecimals } from "../values"

/** Slider with a numeric box in the label row; both edit the same value. */
export function Slider({ node }: { node: SliderNode }) {
  const field = useFieldParam<number>(node)
  const { id, param, label, fallbackName, disabled } = field
  const min = param.override.minimum ?? node.minimum
  const max = param.override.maximum ?? node.maximum
  const step = param.override.step ?? node.step
  const integer = node.integer ?? false
  const decimals = integer ? 0 : stepDecimals(step)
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
        <NumberField
          id={id}
          aria-label={label ? undefined : fallbackName}
          aria-describedby={field.describedBy}
          aria-invalid={Boolean(param.error)}
          size="sm"
          steppers={false}
          className="w-[4.75rem]"
          inputClassName="text-right"
          value={value}
          min={min}
          max={max}
          step={step}
          format={{ maximumFractionDigits: Math.max(decimals, 0), useGrouping: false }}
          onValueChange={(next) => next !== null && commit(next)}
          // A typed value of a stepped integer slider (width / height on the res_step grid) snaps
          // to multiples of the step when the field is left, as upstream's dimRounding.js (6a8cbc01) does
          onValueCommitted={(next) => next !== null && snapsTyped && commit(snapToStep(next, step))}
          disabled={disabled}
        />
      }
    >
      <SliderControl
        getAriaLabel={() => label || fallbackName}
        value={value}
        min={min}
        max={max}
        step={step}
        onValueChange={(next) => commit(snapToStep(Array.isArray(next) ? next[0] : next, step, min))}
        disabled={disabled}
        // as tall as a select or an input (h-8): a slider beside them lines up its label and its track
        className="flex h-8 items-center"
      />
    </ParamField>
  )
}
