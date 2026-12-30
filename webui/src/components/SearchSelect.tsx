/**
 * A select whose popup has a search field: the right control for long lists
 * (checkpoints, samplers with aliases, extension-provided choices).
 * With `allowCustom`, the typed text can be committed as a value.
 */
import { Combobox } from "@base-ui/react/combobox"
import { type ReactNode, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { Check, ChevronDown, CornerDownLeft } from "@/components/icons"
import { MENU_ITEM_BASE_CLASS, POPUP_SURFACE_CLASS } from "@/components/ui/popup-styles"
import { isComposing } from "@/lib/ime"
import { useCollisionPadding } from "@/lib/safe-area"
import { cn } from "@/lib/utils"

export type SelectOption = { value: string; label: string; hint?: string }

export type SearchSelectProps = {
  options: readonly SelectOption[]
  value: string | null
  onValueChange: (value: string) => void
  placeholder?: string
  allowCustom?: boolean
  disabled?: boolean
  id?: string
  className?: string
  "aria-label"?: string
  "aria-labelledby"?: string
  "aria-describedby"?: string
  "aria-invalid"?: boolean
  prefix?: ReactNode
  suffix?: ReactNode
  size?: "sm" | "default"
  popupMinWidth?: string
  emptyContent?: ReactNode
}

const TRIGGER_CLASS =
  "flex w-full min-w-0 items-center justify-between gap-1.5 rounded-sm border border-transparent bg-field pr-2 pl-2.5 text-left text-sm whitespace-nowrap transition-[color,background-color,box-shadow] outline-none select-none hover:bg-field-hover focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-focus-ring disabled:cursor-not-allowed disabled:opacity-50 aria-invalid:border-destructive aria-invalid:not-focus-visible:ring-3 aria-invalid:not-focus-visible:ring-destructive/20 data-[size=default]:h-8 data-[size=sm]:h-7"

function triggerName(el: HTMLElement | null): string {
  if (!el) return ""
  const own = el.getAttribute("aria-label")?.trim()
  if (own) return own
  const byIds = (el.getAttribute("aria-labelledby")?.split(/\s+/).filter(Boolean) ?? [])
    .map((id) => el.ownerDocument.getElementById(id)?.textContent?.trim() ?? "")
    .filter(Boolean)
    .join(" ")
  return byIds || (el as HTMLButtonElement).labels?.[0]?.textContent?.trim() || ""
}

export function SearchSelect(props: SearchSelectProps) {
  const collisionPadding = useCollisionPadding()
  const { t } = useTranslation()
  const { options, value, onValueChange, allowCustom = false, size = "default" } = props
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState("")
  const trigger = useRef<HTMLButtonElement>(null)
  const [popupName, setPopupName] = useState("")
  const selected = options.find((o) => o.value === value) ?? (value ? { value, label: value } : null)
  const trimmed = query.trim()
  const offerCustom = allowCustom && trimmed !== "" && !options.some((o) => o.label === trimmed || o.value === trimmed)
  const exact = trimmed ? options.find((o) => o.label.toLowerCase() === trimmed.toLowerCase()) : undefined
  const items = exact ? [exact, ...options.filter((o) => o !== exact)] : options
  const commitCustom = () => {
    onValueChange(trimmed)
    setQuery("")
    setOpen(false)
  }

  return (
    <Combobox.Root<SelectOption>
      items={items}
      value={selected}
      onValueChange={(next) => next && onValueChange(next.value)}
      inputValue={query}
      onInputValueChange={setQuery}
      itemToStringLabel={(o) => o.label}
      itemToStringValue={(o) => o.value}
      isItemEqualToValue={(a, b) => a.value === b.value}
      disabled={props.disabled}
      autoHighlight={!allowCustom}
      open={open}
      onOpenChange={(nextOpen) => {
        setOpen(nextOpen)
        if (nextOpen) setPopupName(triggerName(trigger.current))
        else setQuery("")
      }}
    >
      <Combobox.Trigger
        ref={trigger}
        id={props.id}
        title={selected?.label}
        aria-label={props["aria-label"]}
        aria-labelledby={props["aria-labelledby"]}
        aria-describedby={props["aria-describedby"]}
        aria-invalid={props["aria-invalid"] || undefined}
        data-size={size}
        className={cn(TRIGGER_CLASS, props.className)}
      >
        {props.prefix}
        <span className={cn("min-w-0 flex-1 truncate", !selected && "text-muted-foreground")}>{selected ? selected.label : (props.placeholder ?? t("Select…"))}</span>
        {props.suffix ? <span aria-hidden className="max-w-[60%] shrink-0 truncate text-xs text-muted-foreground tabular-nums">{props.suffix}</span> : null}
        <ChevronDown className="size-4 shrink-0 text-muted-foreground" aria-hidden />
      </Combobox.Trigger>
      <Combobox.Portal>
        <Combobox.Positioner collisionPadding={collisionPadding} sideOffset={4} align="start" className="isolate z-50">
          <Combobox.Popup
            data-slot="combobox-content"
            aria-label={popupName || props.placeholder || t("Options")}
            style={props.popupMinWidth ? { width: `max(var(--anchor-width), min(${props.popupMinWidth}, var(--available-width)))` } : undefined}
            className={cn("cn-menu-translucent flex max-h-[min(24rem,var(--available-height))] w-(--anchor-width) min-w-56 max-w-[min(32rem,var(--available-width))] flex-col overflow-hidden", POPUP_SURFACE_CLASS)}
          >
            <div className="border-b p-1">
              <Combobox.Input
                aria-label={t("Search…")}
                placeholder={t("Search…")}
                className="h-8 w-full rounded-md bg-input/30 px-2 text-sm outline-none placeholder:text-muted-foreground focus-visible:ring-3 focus-visible:ring-focus-ring"
                onKeyDown={(e) => {
                  if (e.key === "Enter" && offerCustom && !isComposing(e) && !e.currentTarget.getAttribute("aria-activedescendant")) {
                    e.preventDefault()
                    commitCustom()
                  }
                }}
              />
            </div>
            {offerCustom ? (
              <button
                type="button"
                className="mx-1 mt-1 flex items-center gap-2 rounded-md px-2 py-1.5 text-left text-sm outline-none hover:bg-accent focus-visible:ring-3 focus-visible:ring-focus-ring"
                onClick={commitCustom}
              >
                <CornerDownLeft className="size-3.5 text-muted-foreground" aria-hidden />
                <span className="truncate">{t("Use “{{value}}”", { value: trimmed })}</span>
              </button>
            ) : null}
            {options.length === 0 && props.emptyContent ? (
              <div className="p-3">{props.emptyContent}</div>
            ) : (
              <Combobox.Empty className="px-3 py-5 text-center text-sm text-muted-foreground empty:p-0">{t("No matches")}</Combobox.Empty>
            )}
            <Combobox.List className="min-h-0 flex-1 scroll-py-1 overflow-y-auto overscroll-contain p-1 empty:hidden">
              {(option: SelectOption, index: number) => (
                <Combobox.Item
                  data-slot="combobox-item"
                  key={option.value}
                  index={index}
                  value={option}
                  className={cn(MENU_ITEM_BASE_CLASS, "gap-2 py-1.5 pr-8 pl-2 data-highlighted:bg-accent data-highlighted:text-accent-foreground")}
                >
                  <span title={option.label} className="min-w-0 flex-1 truncate">{option.label}</span>
                  {option.hint ? <span className="shrink-0 text-xs text-muted-foreground">{option.hint}</span> : null}
                  <Combobox.ItemIndicator className="absolute right-2 flex size-4 items-center justify-center">
                    <Check className="size-4" aria-hidden />
                  </Combobox.ItemIndicator>
                </Combobox.Item>
              )}
            </Combobox.List>
          </Combobox.Popup>
        </Combobox.Positioner>
      </Combobox.Portal>
    </Combobox.Root>
  )
}
