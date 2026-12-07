import { Dices, Recycle } from "@/components/icons"
import { use } from "react"
import { lastResult, useProgress } from "@/api/progress"
import { TooltipButton } from "@/components/TooltipButton"
import { NumberField } from "@/components/ui/number-field"
import { SeedSourceContext, useForm, useFieldParam } from "../hooks"
import { ParamField } from "../Field"
import { infotextValue } from "../infotext"
import type { SeedNode } from "../schema"

/**
 * Integer seed with "random" (dice → -1) and "reuse" (recycle) buttons; reuse
 * takes the seed of the result the page selected (`SeedSourceProvider`), or
 * of the form's last result.
 */
export function Seed({ node }: { node: SeedNode }) {
  const field = useFieldParam<number>(node)
  const { id, param, label, fallbackName, disabled, t } = field
  const { formId } = useForm()
  const selected = use(SeedSourceContext)
  const key = node.infotext || "Seed"
  const lastSeed = useProgress((s) => infotextValue(selected === undefined ? lastResult(s, formId)?.infotext : selected, key))

  return (
    <ParamField field={field}>
      <div className="flex items-center gap-1.5">
        <NumberField
          id={id}
          aria-label={label ? undefined : fallbackName}
          aria-describedby={field.describedBy}
          aria-invalid={Boolean(param.error)}
          className="flex-1"
          value={typeof param.value === "number" ? param.value : -1}
          min={-1}
          step={1}
          format={{ maximumFractionDigits: 0, useGrouping: false }}
          onValueChange={(next) => next !== null && param.setValue(Math.round(next))}
          disabled={disabled}
        />
        <TooltipButton variant="outline" size="icon" className="shrink-0" label={t("Random seed")} onClick={() => param.setValue(-1)} disabled={disabled}>
          <Dices />
        </TooltipButton>
        <TooltipButton
          variant="outline"
          size="icon"
          className="shrink-0"
          label={lastSeed === null ? t("Reuse seed from the last image") : t("Reuse seed {{seed}}", { seed: lastSeed })}
          onClick={() => lastSeed !== null && param.setValue(lastSeed)}
          disabled={disabled || lastSeed === null}
        >
          <Recycle />
        </TooltipButton>
      </div>
    </ParamField>
  )
}
