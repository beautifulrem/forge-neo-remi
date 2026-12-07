import { NumberField } from "@/components/ui/number-field"
import { ParamField } from "../Field"
import { useFieldParam } from "../hooks"
import type { NumberNode } from "../schema"
import { coerceNumber, stepDecimals } from "../values"

export function NumberInput({ node }: { node: NumberNode }) {
  const field = useFieldParam<number | null>(node)
  const { id, param, label, fallbackName, disabled } = field
  const step = param.override.step ?? node.step ?? (node.integer ? 1 : undefined)
  const decimals = node.integer ? 0 : (node.precision ?? (step ? stepDecimals(step) : 6))
  const minimum = param.override.minimum ?? node.minimum
  const maximum = param.override.maximum ?? node.maximum

  return (
    <ParamField field={field}>
      <NumberField
        id={id}
        aria-label={label ? undefined : fallbackName}
        aria-describedby={field.describedBy}
        aria-invalid={Boolean(param.error)}
        value={typeof param.value === "number" ? param.value : null}
        min={minimum ?? undefined}
        max={maximum ?? undefined}
        step={step}
        format={{ maximumFractionDigits: decimals, useGrouping: false }}
        onValueChange={(next) => {
          if (next === null) return
          param.setValue(coerceNumber(node, next, { minimum, maximum }))
        }}
        disabled={disabled}
      />
    </ParamField>
  )
}
