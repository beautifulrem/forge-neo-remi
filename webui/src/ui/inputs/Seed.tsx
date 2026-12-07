import { Dices, Recycle } from "@/components/icons"
import { use } from "react"
import { lastResult, useProgress } from "@/api/progress"
import { Button } from "@/components/ui/button"
import { NumberField } from "@/components/ui/number-field"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { SeedSourceContext, useForm, useFieldParam } from "../hooks"
import { ParamField } from "../Field"
import { infotextValue } from "../infotext"
import type { SeedNode } from "../schema"

function IconButton(props: { label: string; onClick: () => void; disabled?: boolean; children: React.ReactNode }) {
  return (
    <Tooltip>
      <TooltipTrigger
        render={
          <Button
            variant="outline"
            size="icon"
            aria-label={props.label}
            onClick={props.onClick}
            disabled={props.disabled}
            className="shrink-0"
          />
        }
      >
        {props.children}
      </TooltipTrigger>
      <TooltipContent>{props.label}</TooltipContent>
    </Tooltip>
  )
}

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
        <IconButton label={t("Random seed")} onClick={() => param.setValue(-1)} disabled={disabled}>
          <Dices />
        </IconButton>
        <IconButton
          label={lastSeed === null ? t("Reuse seed from the last image") : t("Reuse seed {{seed}}", { seed: lastSeed })}
          onClick={() => lastSeed !== null && param.setValue(lastSeed)}
          disabled={disabled || lastSeed === null}
        >
          <Recycle />
        </IconButton>
      </div>
    </ParamField>
  )
}
