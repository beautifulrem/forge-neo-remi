/** Popover (Base UI Popover) with shadcn's API. */
import { Popover as PopoverPrimitive } from "@base-ui/react/popover"
import { cn } from "cn"
import { useCollisionPadding } from "@/lib/safe-area"
import { POPUP_SLIDE_CLASS, POPUP_SURFACE_CLASS, type PositionerAlignKeys } from "./popup-styles"

export const Popover = (props: PopoverPrimitive.Root.Props) => <PopoverPrimitive.Root data-slot="popover" {...props} />
export const PopoverTrigger = (props: PopoverPrimitive.Trigger.Props) => <PopoverPrimitive.Trigger data-slot="popover-trigger" {...props} />

/**
 * The popup is a `role="dialog"`: it needs an accessible name (axe
 * `aria-dialog-name`), so callers must pass `aria-label` or `aria-labelledby`.
 */
type PopoverName = { "aria-label": string; "aria-labelledby"?: never } | { "aria-labelledby": string; "aria-label"?: never }

type PopoverPositionerProps = PopoverPrimitive.Positioner.Props

export function PopoverContent({
  className,
  align = "center",
  alignOffset = 0,
  side = "bottom",
  sideOffset = 4,
  anchor,
  ...props
}: Omit<PopoverPrimitive.Popup.Props, "aria-label" | "aria-labelledby"> & PopoverName & Pick<PopoverPositionerProps, PositionerAlignKeys | "anchor">) {
  const collisionPadding = useCollisionPadding()
  return (
    <PopoverPrimitive.Portal>
      <PopoverPrimitive.Positioner collisionPadding={collisionPadding} align={align} alignOffset={alignOffset} side={side} sideOffset={sideOffset} anchor={anchor} className="isolate z-50">
        <PopoverPrimitive.Popup
          data-slot="popover-content"
          className={cn(
            "z-50 flex max-h-(--available-height) w-72 flex-col gap-2.5 overflow-x-hidden overflow-y-auto overscroll-contain p-2.5 text-sm outline-hidden",
            POPUP_SURFACE_CLASS,
            POPUP_SLIDE_CLASS,
            className,
          )}
          {...props}
        />
      </PopoverPrimitive.Positioner>
    </PopoverPrimitive.Portal>
  )
}
