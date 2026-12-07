/** Dropdown menu (Base UI Menu) with shadcn's API. */
import * as React from "react"
import { Menu as MenuPrimitive } from "@base-ui/react/menu"
import { cn } from "cn"
import { Check, ChevronRight } from "@/components/icons"
import { useCollisionPadding } from "@/lib/safe-area"
import { MENU_FOCUS_CLASS, MENU_ITEM_BASE_CLASS, POPUP_SLIDE_CLASS, POPUP_SURFACE_CLASS, type PositionerAlignKeys } from "./popup-styles"

const CHECKABLE_ITEM_CLASS = cn(MENU_ITEM_BASE_CLASS, "pr-8 focus:bg-accent focus:text-accent-foreground focus:**:text-accent-foreground data-inset:pl-7")

export const DropdownMenu = (props: MenuPrimitive.Root.Props) => <MenuPrimitive.Root data-slot="dropdown-menu" {...props} />
export const DropdownMenuTrigger = (props: MenuPrimitive.Trigger.Props) => <MenuPrimitive.Trigger data-slot="dropdown-menu-trigger" {...props} />
export const DropdownMenuGroup = (props: MenuPrimitive.Group.Props) => <MenuPrimitive.Group data-slot="dropdown-menu-group" {...props} />
export const DropdownMenuSub = (props: MenuPrimitive.SubmenuRoot.Props) => <MenuPrimitive.SubmenuRoot data-slot="dropdown-menu-sub" {...props} />
export const DropdownMenuRadioGroup = (props: MenuPrimitive.RadioGroup.Props) => <MenuPrimitive.RadioGroup data-slot="dropdown-menu-radio-group" {...props} />

type MenuPositionerProps = MenuPrimitive.Positioner.Props

export function DropdownMenuContent({
  align = "start",
  alignOffset = 0,
  side = "bottom",
  sideOffset = 4,
  anchor,
  className,
  ...props
}: MenuPrimitive.Popup.Props & Pick<MenuPositionerProps, PositionerAlignKeys | "anchor">) {
  const collisionPadding = useCollisionPadding()
  return (
    <MenuPrimitive.Portal>
      <MenuPrimitive.Positioner collisionPadding={collisionPadding} className="isolate z-50 outline-none" align={align} alignOffset={alignOffset} side={side} sideOffset={sideOffset} anchor={anchor}>
        <MenuPrimitive.Popup
          data-slot="dropdown-menu-content"
          className={cn(
            "cn-menu-target cn-menu-translucent z-50 max-h-(--available-height) w-(--anchor-width) min-w-32 overflow-x-hidden overflow-y-auto p-1 outline-none data-closed:overflow-hidden",
            POPUP_SURFACE_CLASS,
            POPUP_SLIDE_CLASS,
            className,
          )}
          {...props}
        />
      </MenuPrimitive.Positioner>
    </MenuPrimitive.Portal>
  )
}

export const DropdownMenuLabel = ({ className, inset, ...props }: MenuPrimitive.GroupLabel.Props & { inset?: boolean }) => (
  <MenuPrimitive.GroupLabel data-slot="dropdown-menu-label" data-inset={inset} className={cn("px-1.5 py-1 text-xs font-medium text-muted-foreground data-inset:pl-7", className)} {...props} />
)

export const DropdownMenuItem = ({ className, inset, variant = "default", ...props }: MenuPrimitive.Item.Props & { inset?: boolean; variant?: "default" | "destructive" }) => (
  <MenuPrimitive.Item
    data-slot="dropdown-menu-item"
    data-inset={inset}
    data-variant={variant}
    className={cn(
      MENU_ITEM_BASE_CLASS,
      MENU_FOCUS_CLASS,
      "group/dropdown-menu-item pr-1.5 data-inset:pl-7 data-[variant=destructive]:text-destructive data-[variant=destructive]:focus:bg-destructive/10 data-[variant=destructive]:focus:text-destructive dark:data-[variant=destructive]:focus:bg-destructive/20 data-[variant=destructive]:*:[svg]:text-destructive",
      className,
    )}
    {...props}
  />
)

export const DropdownMenuSubTrigger = ({ className, inset, children, ...props }: MenuPrimitive.SubmenuTrigger.Props & { inset?: boolean }) => (
  <MenuPrimitive.SubmenuTrigger
    data-slot="dropdown-menu-sub-trigger"
    data-inset={inset}
    className={cn(MENU_ITEM_BASE_CLASS, MENU_FOCUS_CLASS, "pr-1.5 data-inset:pl-7 data-popup-open:bg-accent data-popup-open:text-accent-foreground data-open:bg-accent data-open:text-accent-foreground", className)}
    {...props}
  >
    {children}
    <ChevronRight className="cn-rtl-flip ml-auto" />
  </MenuPrimitive.SubmenuTrigger>
)

export const DropdownMenuSubContent = ({ align = "start", alignOffset = -3, side = "right", sideOffset = 0, className, ...props }: React.ComponentProps<typeof DropdownMenuContent>) => (
  <DropdownMenuContent data-slot="dropdown-menu-sub-content" className={cn("w-auto min-w-[96px] shadow-lg", className)} align={align} alignOffset={alignOffset} side={side} sideOffset={sideOffset} {...props} />
)

export const DropdownMenuCheckboxItem = ({ className, children, checked, inset, ...props }: MenuPrimitive.CheckboxItem.Props & { inset?: boolean }) => (
  <MenuPrimitive.CheckboxItem data-slot="dropdown-menu-checkbox-item" data-inset={inset} className={cn(CHECKABLE_ITEM_CLASS, className)} checked={checked} {...props}>
    <span className="pointer-events-none absolute right-2 flex items-center justify-center" data-slot="dropdown-menu-checkbox-item-indicator">
      <MenuPrimitive.CheckboxItemIndicator><Check /></MenuPrimitive.CheckboxItemIndicator>
    </span>
    {children}
  </MenuPrimitive.CheckboxItem>
)

export const DropdownMenuRadioItem = ({ className, children, inset, ...props }: MenuPrimitive.RadioItem.Props & { inset?: boolean }) => (
  <MenuPrimitive.RadioItem data-slot="dropdown-menu-radio-item" data-inset={inset} className={cn(CHECKABLE_ITEM_CLASS, className)} {...props}>
    <span className="pointer-events-none absolute right-2 flex items-center justify-center" data-slot="dropdown-menu-radio-item-indicator">
      <MenuPrimitive.RadioItemIndicator><Check /></MenuPrimitive.RadioItemIndicator>
    </span>
    {children}
  </MenuPrimitive.RadioItem>
)

export const DropdownMenuSeparator = ({ className, ...props }: MenuPrimitive.Separator.Props) => (
  <MenuPrimitive.Separator data-slot="dropdown-menu-separator" className={cn("-mx-1 my-1 h-px bg-border", className)} {...props} />
)

export const DropdownMenuShortcut = ({ className, ...props }: React.ComponentProps<"span">) => (
  <span data-slot="dropdown-menu-shortcut" className={cn("ml-auto text-xs tracking-widest text-muted-foreground group-focus/dropdown-menu-item:text-accent-foreground", className)} {...props} />
)
