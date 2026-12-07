import * as React from "react"
import { Combobox as ComboboxPrimitive } from "@base-ui/react/combobox"
import { cn } from "cn"
import { Check, X } from "@/components/icons"
import { Button } from "@/components/ui/button"
import { useCollisionPadding } from "@/lib/safe-area"
import { MENU_ITEM_BASE_CLASS, POPUP_SLIDE_CLASS, POPUP_SURFACE_CLASS, type PositionerAlignKeys } from "./popup-styles"

const COMBOBOX_CHIPS_CLASS =
  "flex min-h-8 flex-wrap items-center gap-1 rounded-sm border border-transparent bg-field px-2.5 py-1 text-sm transition-colors focus-within:border-ring focus-within:ring-3 focus-within:ring-focus-ring has-aria-invalid:border-destructive has-aria-invalid:not-focus-within:ring-3 has-aria-invalid:not-focus-within:ring-destructive/20 has-data-[slot=combobox-chip]:px-1 dark:has-aria-invalid:not-focus-within:ring-destructive/40"
const COMBOBOX_CHIP_CLASS =
  "flex h-[calc(--spacing(5.25))] w-fit items-center justify-center gap-1 rounded-xs bg-muted px-1.5 text-xs font-medium whitespace-nowrap text-foreground has-disabled:pointer-events-none has-disabled:cursor-not-allowed has-disabled:opacity-50 has-data-[slot=combobox-chip-remove]:pr-0"

export const Combobox = ComboboxPrimitive.Root
export const ComboboxValue = (props: ComboboxPrimitive.Value.Props) => <ComboboxPrimitive.Value data-slot="combobox-value" {...props} />

type ComboboxPositionerProps = ComboboxPrimitive.Positioner.Props

export function ComboboxContent({
  className,
  side = "bottom",
  sideOffset = 6,
  align = "start",
  alignOffset = 0,
  anchor,
  ...props
}: ComboboxPrimitive.Popup.Props & Pick<ComboboxPositionerProps, PositionerAlignKeys | "anchor">) {
  const collisionPadding = useCollisionPadding()
  return (
    <ComboboxPrimitive.Portal>
      <ComboboxPrimitive.Positioner collisionPadding={collisionPadding} side={side} sideOffset={sideOffset} align={align} alignOffset={alignOffset} anchor={anchor} className="isolate z-50">
        <ComboboxPrimitive.Popup
          data-slot="combobox-content"
          data-chips={!!anchor}
          className={cn(
            "cn-menu-target cn-menu-translucent group/combobox-content relative max-h-(--available-height) w-(--anchor-width) max-w-(--available-width) min-w-[calc(var(--anchor-width)+--spacing(7))] overflow-hidden data-[chips=true]:min-w-(--anchor-width)",
            POPUP_SURFACE_CLASS,
            POPUP_SLIDE_CLASS,
            className,
          )}
          {...props}
        />
      </ComboboxPrimitive.Positioner>
    </ComboboxPrimitive.Portal>
  )
}

export const ComboboxList = ({ className, ...props }: ComboboxPrimitive.List.Props) => (
  <ComboboxPrimitive.List
    data-slot="combobox-list"
    className={cn("no-scrollbar max-h-[min(calc(--spacing(72)---spacing(9)),calc(var(--available-height)---spacing(9)))] scroll-py-1 overflow-y-auto overscroll-contain p-1 data-empty:p-0", className)}
    {...props}
  />
)

export const ComboboxItem = ({ className, children, ...props }: ComboboxPrimitive.Item.Props) => (
  <ComboboxPrimitive.Item
    data-slot="combobox-item"
    className={cn(MENU_ITEM_BASE_CLASS, "w-full gap-2 pr-8 data-highlighted:bg-accent data-highlighted:text-accent-foreground not-data-[variant=destructive]:data-highlighted:**:text-accent-foreground", className)}
    {...props}
  >
    {children}
    <ComboboxPrimitive.ItemIndicator render={<span className="pointer-events-none absolute right-2 flex size-4 items-center justify-center" />}>
      <Check className="pointer-events-none" />
    </ComboboxPrimitive.ItemIndicator>
  </ComboboxPrimitive.Item>
)

export const ComboboxEmpty = ({ className, ...props }: ComboboxPrimitive.Empty.Props) => (
  <ComboboxPrimitive.Empty data-slot="combobox-empty" className={cn("hidden w-full justify-center py-2 text-center text-sm text-muted-foreground group-data-empty/combobox-content:flex", className)} {...props} />
)

export const ComboboxChips = ({ className, ...props }: React.ComponentPropsWithRef<typeof ComboboxPrimitive.Chips> & ComboboxPrimitive.Chips.Props) => (
  <ComboboxPrimitive.Chips data-slot="combobox-chips" className={cn(COMBOBOX_CHIPS_CLASS, className)} {...props} />
)

export const ComboboxChip = ({ className, children, showRemove = true, ...props }: ComboboxPrimitive.Chip.Props & { showRemove?: boolean }) => (
  <ComboboxPrimitive.Chip data-slot="combobox-chip" className={cn(COMBOBOX_CHIP_CLASS, className)} {...props}>
    {children}
    {showRemove && (
      <ComboboxPrimitive.ChipRemove render={<Button variant="ghost" size="icon-xs" />} className="-ml-1 opacity-50 hover:opacity-100" data-slot="combobox-chip-remove">
        <X className="pointer-events-none" />
      </ComboboxPrimitive.ChipRemove>
    )}
  </ComboboxPrimitive.Chip>
)

export const ComboboxChipsInput = ({ className, ...props }: ComboboxPrimitive.Input.Props) => (
  <ComboboxPrimitive.Input data-slot="combobox-chip-input" className={cn("min-w-16 flex-1 outline-none", className)} {...props} />
)

export const useComboboxAnchor = () => React.useRef<HTMLDivElement | null>(null)
