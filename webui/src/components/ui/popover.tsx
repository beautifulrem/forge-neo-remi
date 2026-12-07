/** Popover (Base UI Popover) with shadcn's API. */
import { Popover as PopoverPrimitive } from "@base-ui/react/popover"
import { cn } from "cn"
import { useCollisionPadding } from "@/lib/safe-area"
import { POPUP_SLIDE_CLASS, POPUP_SURFACE_CLASS } from "./popup-styles"

function Popover({ ...props }: PopoverPrimitive.Root.Props) {
  return <PopoverPrimitive.Root data-slot="popover" {...props} />
}

function PopoverTrigger({ ...props }: PopoverPrimitive.Trigger.Props) {
  return <PopoverPrimitive.Trigger data-slot="popover-trigger" {...props} />
}

/**
 * The popup is a `role="dialog"`: it needs an accessible name (axe
 * `aria-dialog-name`), so callers must pass `aria-label` or `aria-labelledby`.
 */
type PopoverName =
  | { "aria-label": string; "aria-labelledby"?: never }
  | { "aria-labelledby": string; "aria-label"?: never }

function PopoverContent({
  className,
  align = "center",
  alignOffset = 0,
  side = "bottom",
  sideOffset = 4,
  anchor,
  ...props
}: Omit<PopoverPrimitive.Popup.Props, "aria-label" | "aria-labelledby"> &
  PopoverName &
  Pick<
    PopoverPrimitive.Positioner.Props,
    "align" | "alignOffset" | "side" | "sideOffset" | "anchor"
  >) {
  const collisionPadding = useCollisionPadding()
  return (
    <PopoverPrimitive.Portal>
      <PopoverPrimitive.Positioner
        collisionPadding={collisionPadding}
        align={align}
        alignOffset={alignOffset}
        side={side}
        sideOffset={sideOffset}
        anchor={anchor}
        className="isolate z-50"
      >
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

export { Popover, PopoverContent, PopoverTrigger }
