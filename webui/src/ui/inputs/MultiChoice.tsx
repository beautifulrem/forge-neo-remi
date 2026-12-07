import { useState } from "react"
import { Checkbox } from "@/components/ui/checkbox"
import { ParamField } from "../Field"
import { useFieldParam } from "../hooks"
import type { MultiChoiceNode } from "../schema"
import { type ChipOption, ChipsSelect, type ChipValue } from "./ChipsSelect"

export function MultiChoice({ node }: { node: MultiChoiceNode }) {
  const field = useFieldParam<ChipValue[]>(node)
  const { id, param, label, fallbackName, disabled, describedBy: ariaDescribedBy, t } = field
  const [query, setQuery] = useState("")
  const selected = Array.isArray(param.value) ? param.value : []
  const options: ChipOption[] = (param.override.choices ?? node.choices ?? []).map((c) => ({ value: c.value, label: t(c.label) }))

  const control =
    node.style === "checkboxes" ? (
      <div
        role="group"
        aria-labelledby={label ? `${id}-label` : undefined}
        aria-label={label ? undefined : fallbackName}
        aria-describedby={ariaDescribedBy}
        className="flex flex-wrap gap-x-4 gap-y-2"
      >
        {options.map((option, index) => {
          const optionId = `${id}-option-${index}` // values may contain spaces (id references split on them)
          const checked = selected.includes(option.value)
          return (
            <div key={String(option.value)} className="flex items-center gap-2">
              <Checkbox
                id={optionId}
                checked={checked}
                aria-invalid={param.error ? true : undefined}
                disabled={disabled}
                onCheckedChange={(on) =>
                  param.setValue(
                    on
                      ? options.map((o) => o.value).filter((v) => v === option.value || selected.includes(v))
                      : selected.filter((v) => v !== option.value),
                  )
                }
              />
              <label htmlFor={optionId} className="text-sm select-none">
                {option.label}
              </label>
            </div>
          )
        })}
      </div>
    ) : (
      <ChipsSelect
        id={id}
        options={options}
        selected={selected}
        onChange={param.setValue}
        allowCustom={node.allow_custom ?? false}
        disabled={disabled}
        ariaLabel={label ? undefined : fallbackName}
        ariaDescribedBy={ariaDescribedBy}
        invalid={Boolean(param.error)}
        query={query}
        setQuery={setQuery}
      />
    )

  return (
    <ParamField field={field} labelFor={node.style !== "checkboxes"}>
      {control}
    </ParamField>
  )
}
