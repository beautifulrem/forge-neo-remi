/** Multi-choice chips select built on Base UI Combobox. */
import { useTranslation } from "react-i18next"
import {
  Combobox, ComboboxChip, ComboboxChips, ComboboxChipsInput, ComboboxContent,
  ComboboxEmpty, ComboboxItem, ComboboxList, ComboboxValue, useComboboxAnchor,
} from "@/components/ui/combobox"
import { isComposing } from "@/lib/ime"

export type ChipValue = string | number
export type ChipOption = { value: ChipValue; label: string }

export type ChipsSelectProps = {
  id: string
  options: readonly ChipOption[]
  selected: readonly ChipValue[]
  onChange: (next: ChipValue[]) => void
  allowCustom: boolean
  disabled?: boolean
  ariaLabel?: string
  ariaDescribedBy?: string
  invalid?: boolean
  busy?: boolean
  placeholder?: string
  emptyText?: string
  onOpenChange?: (open: boolean) => void
  query: string
  setQuery: (query: string) => void
}

export function ChipsSelect(props: ChipsSelectProps) {
  const { t } = useTranslation()
  const anchor = useComboboxAnchor()
  const { query, setQuery } = props
  const byValue = new Map(props.options.map((o) => [o.value, o]))
  const selectedOptions = props.selected.map((v) => byValue.get(v) ?? { value: v, label: String(v) })

  const addCustom = () => {
    const text = query.trim()
    if (!props.allowCustom || !text || props.selected.includes(text)) return false
    if (props.options.some((o) => o.label === text)) return false
    props.onChange([...props.selected, text])
    setQuery("")
    return true
  }

  return (
    <Combobox<ChipOption, true>
      multiple
      items={props.options}
      value={selectedOptions}
      onValueChange={(next) => props.onChange(next.map((o) => o.value))}
      inputValue={query}
      onInputValueChange={setQuery}
      onOpenChange={props.onOpenChange}
      itemToStringLabel={(o) => o.label}
      isItemEqualToValue={(a, b) => a.value === b.value}
      disabled={props.disabled}
    >
      <ComboboxChips ref={anchor} className="w-full">
        <ComboboxValue>
          {(values: ChipOption[]) => (
            <>
              {values.map((option) => <ComboboxChip key={String(option.value)}>{option.label}</ComboboxChip>)}
              <ComboboxChipsInput
                id={props.id}
                aria-label={props.ariaLabel}
                aria-describedby={props.ariaDescribedBy}
                aria-invalid={props.invalid || undefined}
                aria-busy={props.busy || undefined}
                placeholder={values.length === 0 ? (props.placeholder ?? t("Select…")) : undefined}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !isComposing(e) && addCustom()) e.preventDefault()
                }}
              />
            </>
          )}
        </ComboboxValue>
      </ComboboxChips>
      <ComboboxContent anchor={anchor}>
        <ComboboxEmpty>{props.emptyText ?? (props.allowCustom ? t("Press Enter to add") : t("No matches"))}</ComboboxEmpty>
        <ComboboxList>
          {(option: ChipOption) => <ComboboxItem key={String(option.value)} value={option}>{option.label}</ComboboxItem>}
        </ComboboxList>
      </ComboboxContent>
    </Combobox>
  )
}
