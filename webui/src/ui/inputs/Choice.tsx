import { useRef } from "react"
import { SearchSelect } from "@/components/SearchSelect"
import { Segmented } from "@/components/Segmented"
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group"
import { OptionSelect } from "@/components/ui/select"
import { ParamField } from "../Field"
import { useFieldParam } from "../hooks"
import type { ChoiceNode, ChoiceOption } from "../schema"
import { useSegmentsFit } from "./segment-fit"

/** Up to this many short options render as a segmented control (radio style). */
const SEGMENTED_MAX = 5
const SEGMENTED_LABEL_MAX = 14
/** Longer dropdown lists get a search field. */
const PLAIN_SELECT_MAX = 12

type Value = string | number

export function Choice({ node }: { node: ChoiceNode }) {
  const field = useFieldParam<Value | null>(node)
  const { id, param, label, fallbackName, disabled, t } = field
  const choices: ChoiceOption[] = param.override.choices ?? node.choices ?? []
  // choice tooltips are keyed by the untranslated label
  const options = choices.map((c) => ({ value: c.value, label: t(c.label), hint: node.choice_hints?.[c.label] ? t(node.choice_hints[c.label]!) : undefined }))
  const labelId = `${id}-label`
  const value = param.value ?? null
  const aria = { "aria-describedby": field.describedBy, "aria-invalid": param.error ? true : undefined }
  const radio = node.style === "radio"
  const fitRef = useRef<HTMLDivElement>(null)
  const short = radio && options.length <= SEGMENTED_MAX && options.every((o) => o.label.length <= SEGMENTED_LABEL_MAX)
  // the translated labels must fit their segments, else radios (no ellipsised option)
  const fits = useSegmentsFit(
    fitRef,
    options.map((o) => o.label),
    short,
  )

  let control
  if (radio) {
    control = short && fits ? (
      <Segmented
        options={options}
        value={value}
        onValueChange={param.setValue}
        disabled={disabled}
        aria-labelledby={label ? labelId : undefined}
        aria-label={label ? undefined : fallbackName}
        {...aria}
        className="w-full"
      />
    ) : (
      <RadioGroup
        value={value}
        onValueChange={(next) => param.setValue(next as Value)}
        disabled={disabled}
        aria-labelledby={label ? labelId : undefined}
        aria-label={label ? undefined : fallbackName}
        {...aria}
        className="flex flex-wrap gap-x-4 gap-y-2"
      >
        {options.map((option, index) => {
          // index-based: values may contain spaces, which break id references (aria-labelledby)
          const optionId = `${id}-option-${index}`
          return (
            <div key={String(option.value)} className="flex items-center gap-2">
              <RadioGroupItem id={optionId} value={option.value} />
              <label htmlFor={optionId} title={option.hint} className="text-sm select-none">
                {option.label}
              </label>
            </div>
          )
        })}
      </RadioGroup>
    )
  } else if (options.length <= PLAIN_SELECT_MAX && !node.allow_custom) {
    control = (
      <OptionSelect<Value>
        id={id}
        options={options.map((o) => ({ value: o.value, label: o.label, title: o.hint }))}
        value={value}
        onValueChange={param.setValue}
        disabled={disabled}
        placeholder={t("Select…")}
        aria-label={label ? undefined : fallbackName}
        {...aria}
        className="w-full"
      />
    )
  } else {
    // SearchSelect works on strings; map numeric values through their string form.
    const byString = new Map(options.map((o) => [String(o.value), o.value]))
    control = (
      <SearchSelect
        id={id}
        options={options.map((o) => ({ value: String(o.value), label: o.label }))}
        value={value === null ? null : String(value)}
        onValueChange={(next) => param.setValue(byString.get(next) ?? next)}
        allowCustom={node.allow_custom}
        disabled={disabled}
        aria-label={label ? undefined : fallbackName}
        {...aria}
      />
    )
  }

  return (
    <ParamField field={field} labelFor={node.style !== "radio"}>
      {radio ? (
        <div ref={fitRef} className="min-w-0">
          {control}
        </div>
      ) : (
        control
      )}
    </ParamField>
  )
}
