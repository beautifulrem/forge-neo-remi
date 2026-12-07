/** Select (Base UI Select) with shadcn's API. */
import * as React from "react"
import { Select as SelectPrimitive } from "@base-ui/react/select"
import { cn } from "cn"
import { Check, ChevronDown, ChevronUpIcon } from "@/components/icons"
import { useCollisionPadding } from "@/lib/safe-area"
import { MENU_ITEM_BASE_CLASS, POPUP_SLIDE_CLASS, POPUP_SURFACE_CLASS } from "./popup-styles"

const SELECT_TRIGGER_CLASS =
  "flex w-fit items-center justify-between gap-1.5 rounded-sm border border-transparent bg-field py-2 pr-2 pl-2.5 text-sm whitespace-nowrap transition-[color,background-color,box-shadow] outline-none select-none focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-focus-ring disabled:cursor-not-allowed disabled:opacity-50 aria-invalid:border-destructive aria-invalid:not-focus-visible:ring-3 aria-invalid:not-focus-visible:ring-destructive/20 data-placeholder:text-muted-foreground data-[size=default]:h-8 data-[size=sm]:h-7 *:data-[slot=select-value]:block *:data-[slot=select-value]:min-w-0 *:data-[slot=select-value]:truncate hover:bg-field-hover dark:aria-invalid:not-focus-visible:ring-destructive/40 [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-4"

/**
 * A button that sits in a row of selects (header, toolbars) wears their flat field fill. Its hover is
 * repeated under `dark:` so it matches selects in both themes and stays flat while expanded.
 */
export const FIELD_BUTTON_CLASS = "rounded-sm border-transparent bg-field hover:bg-field-hover aria-expanded:bg-field dark:hover:bg-field-hover"

const Select = SelectPrimitive.Root

function SelectValue({ className, ...props }: SelectPrimitive.Value.Props) {
  return <SelectPrimitive.Value data-slot="select-value" className={cn("flex flex-1 text-left", className)} {...props} />
}

function SelectTrigger({ className, size = "default", children, ...props }: SelectPrimitive.Trigger.Props & { size?: "sm" | "default" }) {
  return (
    <SelectPrimitive.Trigger data-slot="select-trigger" data-size={size} className={cn(SELECT_TRIGGER_CLASS, className)} {...props}>
      {children}
      <SelectPrimitive.Icon render={<ChevronDown className="pointer-events-none size-4 text-muted-foreground" />} />
    </SelectPrimitive.Trigger>
  )
}

function SelectContent({
  className,
  children,
  side = "bottom",
  sideOffset = 4,
  align = "center",
  alignOffset = 0,
  alignItemWithTrigger = true,
  ...props
}: SelectPrimitive.Popup.Props &
  Pick<
    SelectPrimitive.Positioner.Props,
    "align" | "alignOffset" | "side" | "sideOffset" | "alignItemWithTrigger"
  >) {
  const collisionPadding = useCollisionPadding()
  return (
    <SelectPrimitive.Portal>
      <SelectPrimitive.Positioner
        collisionPadding={collisionPadding}
        side={side}
        sideOffset={sideOffset}
        align={align}
        alignOffset={alignOffset}
        alignItemWithTrigger={alignItemWithTrigger}
        className="isolate z-50"
      >
        <SelectPrimitive.Popup
          data-slot="select-content"
          data-align-trigger={alignItemWithTrigger}
          className={cn(
            "cn-menu-target cn-menu-translucent relative isolate z-50 max-h-(--available-height) w-(--anchor-width) min-w-36 overflow-x-hidden overflow-y-auto data-[align-trigger=true]:animate-none",
            POPUP_SURFACE_CLASS,
            POPUP_SLIDE_CLASS,
            className,
          )}
          {...props}
        >
          <SelectScrollUpButton />
          <SelectPrimitive.List>{children}</SelectPrimitive.List>
          <SelectScrollDownButton />
        </SelectPrimitive.Popup>
      </SelectPrimitive.Positioner>
    </SelectPrimitive.Portal>
  )
}

function SelectItem({ className, children, ...props }: SelectPrimitive.Item.Props) {
  return (
    <SelectPrimitive.Item
      data-slot="select-item"
      className={cn(
        MENU_ITEM_BASE_CLASS,
        "w-full pr-8 focus:bg-accent focus:text-accent-foreground not-data-[variant=destructive]:focus:**:text-accent-foreground *:[span]:last:flex *:[span]:last:items-center *:[span]:last:gap-2",
        className,
      )}
      {...props}
    >
      <SelectPrimitive.ItemText className="flex flex-1 shrink-0 gap-2 whitespace-nowrap">{children}</SelectPrimitive.ItemText>
      <SelectPrimitive.ItemIndicator render={<span className="pointer-events-none absolute right-2 flex size-4 items-center justify-center" />}>
        <Check className="pointer-events-none" />
      </SelectPrimitive.ItemIndicator>
    </SelectPrimitive.Item>
  )
}

function SelectScrollUpButton({ className, ...props }: React.ComponentProps<typeof SelectPrimitive.ScrollUpArrow>) {
  return (
    <SelectPrimitive.ScrollUpArrow
      data-slot="select-scroll-up-button"
      className={cn("top-0 z-10 flex w-full cursor-default items-center justify-center bg-popover py-1 [&_svg:not([class*='size-'])]:size-4", className)}
      {...props}
    >
      <ChevronUpIcon />
    </SelectPrimitive.ScrollUpArrow>
  )
}

function SelectScrollDownButton({ className, ...props }: React.ComponentProps<typeof SelectPrimitive.ScrollDownArrow>) {
  return (
    <SelectPrimitive.ScrollDownArrow
      data-slot="select-scroll-down-button"
      className={cn("bottom-0 z-10 flex w-full cursor-default items-center justify-center bg-popover py-1 [&_svg:not([class*='size-'])]:size-4", className)}
      {...props}
    >
      <ChevronDown />
    </SelectPrimitive.ScrollDownArrow>
  )
}

type SelectOption<V extends string | number> = {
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
function OptionSelect<V extends string | number>({
  options,
  value,
  onValueChange,
  size = "default",
  placeholder,
  disabled,
  align,
  alignItemWithTrigger,
  id,
  title,
  className,
  ...aria
}: OptionSelectProps<V>) {
  return (
    <Select<V> items={options} value={value} onValueChange={(next) => next !== null && onValueChange(next)} disabled={disabled}>
      <SelectTrigger id={id} size={size} title={title} className={className} {...aria}>
        <SelectValue placeholder={placeholder} />
      </SelectTrigger>
      <SelectContent align={align} alignItemWithTrigger={alignItemWithTrigger}>
        {options.map((option) => (
          <SelectItem key={String(option.value)} value={option.value} disabled={option.disabled} title={option.title}>
            {option.icon}
            {option.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}

export { OptionSelect, Select, SelectContent, SelectItem, SelectTrigger, SelectValue, type SelectOption }
