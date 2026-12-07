/** Select (Base UI Select) with flat `{ value, label }` options. */
import * as React from "react"
import { Select as SelectPrimitive } from "@base-ui/react/select"
import { cn } from "cn"
import { Check, ChevronDown, ChevronUpIcon } from "@/components/icons"
import { useCollisionPadding } from "@/lib/safe-area"
import { MENU_FOCUS_CLASS, MENU_ITEM_BASE_CLASS, POPUP_SLIDE_CLASS, POPUP_SURFACE_CLASS } from "./popup-styles"

const SELECT_TRIGGER_CLASS =
  "flex w-fit items-center justify-between gap-1.5 rounded-sm border border-transparent bg-field py-2 pr-2 pl-2.5 text-sm whitespace-nowrap transition-[color,background-color,box-shadow] outline-none select-none focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-focus-ring disabled:cursor-not-allowed disabled:opacity-50 aria-invalid:border-destructive aria-invalid:not-focus-visible:ring-3 aria-invalid:not-focus-visible:ring-destructive/20 data-placeholder:text-muted-foreground data-[size=default]:h-8 data-[size=sm]:h-7 *:data-[slot=select-value]:block *:data-[slot=select-value]:min-w-0 *:data-[slot=select-value]:truncate hover:bg-field-hover dark:aria-invalid:not-focus-visible:ring-destructive/40 [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-4"

const SCROLL_BTN_CLASS = "z-10 flex w-full cursor-default items-center justify-center bg-popover py-1 [&_svg:not([class*='size-'])]:size-4"

/**
 * A button that sits in a row of selects (header, toolbars) wears their flat field fill. Its hover is
 * repeated under `dark:` so it matches selects in both themes and stays flat while expanded.
 */
export const FIELD_BUTTON_CLASS = "rounded-sm border-transparent bg-field hover:bg-field-hover aria-expanded:bg-field dark:hover:bg-field-hover"

export type SelectOption<V extends string | number> = {
  value: V
  label: string
  icon?: React.ReactNode
  disabled?: boolean
  title?: string
}

type OptionSelectProps<V extends string | number> = {
  options: readonly SelectOption<V>[]
  value: V | null
  onValueChange: (value: V) => void
  size?: "sm" | "default"
  placeholder?: React.ReactNode
  disabled?: boolean
  align?: "start" | "center" | "end"
  alignItemWithTrigger?: boolean
  id?: string
  title?: string
  className?: string
  "aria-label"?: string
  "aria-labelledby"?: string
  "aria-describedby"?: string
  "aria-invalid"?: boolean
}

/** `<Select>` for a flat list of `{ value, label }` options. */
export function OptionSelect<V extends string | number>({
  options,
  value,
  onValueChange,
  size = "default",
  placeholder,
  disabled,
  align = "center",
  alignItemWithTrigger = true,
  id,
  title,
  className,
  ...aria
}: OptionSelectProps<V>) {
  const collisionPadding = useCollisionPadding()
  return (
    <SelectPrimitive.Root<V> items={options} value={value} onValueChange={(next) => next !== null && onValueChange(next)} disabled={disabled}>
      <SelectPrimitive.Trigger data-slot="select-trigger" data-size={size} id={id} title={title} className={cn(SELECT_TRIGGER_CLASS, className)} {...aria}>
        <SelectPrimitive.Value data-slot="select-value" className="flex flex-1 text-left" placeholder={placeholder} />
        <SelectPrimitive.Icon render={<ChevronDown className="pointer-events-none size-4 text-muted-foreground" />} />
      </SelectPrimitive.Trigger>
      <SelectPrimitive.Portal>
        <SelectPrimitive.Positioner collisionPadding={collisionPadding} side="bottom" sideOffset={4} align={align} alignItemWithTrigger={alignItemWithTrigger} className="isolate z-50">
          <SelectPrimitive.Popup
            data-slot="select-content"
            data-align-trigger={alignItemWithTrigger}
            className={cn(
              "cn-menu-target cn-menu-translucent relative isolate z-50 max-h-(--available-height) w-(--anchor-width) min-w-36 overflow-x-hidden overflow-y-auto data-[align-trigger=true]:animate-none",
              POPUP_SURFACE_CLASS,
              POPUP_SLIDE_CLASS,
            )}
          >
            <SelectPrimitive.ScrollUpArrow data-slot="select-scroll-up-button" className={cn("top-0", SCROLL_BTN_CLASS)}><ChevronUpIcon /></SelectPrimitive.ScrollUpArrow>
            <SelectPrimitive.List>
              {options.map((option) => (
                <SelectPrimitive.Item
                  key={String(option.value)}
                  value={option.value}
                  disabled={option.disabled}
                  title={option.title}
                  data-slot="select-item"
                  className={cn(MENU_ITEM_BASE_CLASS, MENU_FOCUS_CLASS, "w-full pr-8 *:[span]:last:flex *:[span]:last:items-center *:[span]:last:gap-2")}
                >
                  <SelectPrimitive.ItemText className="flex flex-1 shrink-0 gap-2 whitespace-nowrap">{option.icon}{option.label}</SelectPrimitive.ItemText>
                  <SelectPrimitive.ItemIndicator render={<span className="pointer-events-none absolute right-2 flex size-4 items-center justify-center" />}>
                    <Check className="pointer-events-none" />
                  </SelectPrimitive.ItemIndicator>
                </SelectPrimitive.Item>
              ))}
            </SelectPrimitive.List>
            <SelectPrimitive.ScrollDownArrow data-slot="select-scroll-down-button" className={cn("bottom-0", SCROLL_BTN_CLASS)}><ChevronDown /></SelectPrimitive.ScrollDownArrow>
          </SelectPrimitive.Popup>
        </SelectPrimitive.Positioner>
      </SelectPrimitive.Portal>
    </SelectPrimitive.Root>
  )
}
