/** Shared Tailwind surface, slide-in, item, and modal positioning utilities for Base UI popups & dialogs. */

export const POPUP_SURFACE_CLASS =
  "origin-(--transform-origin) rounded-xl bg-popover text-popover-foreground shadow-md ring-1 ring-foreground/10 duration-150 data-open:animate-in data-open:fade-in-0 data-open:zoom-in-95 data-closed:animate-out data-closed:fade-out-0 data-closed:zoom-out-95"

export const POPUP_SLIDE_CLASS =
  "data-[side=bottom]:slide-in-from-top-2 data-[side=inline-end]:slide-in-from-left-2 data-[side=inline-start]:slide-in-from-right-2 data-[side=left]:slide-in-from-right-2 data-[side=right]:slide-in-from-left-2 data-[side=top]:slide-in-from-bottom-2"

export const MENU_ITEM_BASE_CLASS =
  "relative flex cursor-default items-center gap-1.5 rounded-md py-1 pl-1.5 text-sm outline-none select-none data-disabled:pointer-events-none data-disabled:opacity-50 [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-4"

export const MENU_FOCUS_CLASS =
  "focus:bg-accent focus:text-accent-foreground not-data-[variant=destructive]:focus:**:text-accent-foreground"

export const MODAL_OVERLAY_CLASS =
  "fixed inset-0 isolate z-50 bg-black/35 duration-150 data-open:animate-in data-open:fade-in-0 data-closed:animate-out data-closed:fade-out-0"

export const MODAL_CENTER_CLASS =
  "fixed top-[calc(50%+(env(safe-area-inset-top)-env(safe-area-inset-bottom))/2)] left-[calc(50%+(env(safe-area-inset-left)-env(safe-area-inset-right))/2)] z-50 grid max-h-[calc(100dvh-2rem-env(safe-area-inset-top)-env(safe-area-inset-bottom))] w-[calc(100%-2rem-env(safe-area-inset-left)-env(safe-area-inset-right))] -translate-x-1/2 -translate-y-1/2 gap-4 overflow-x-hidden overflow-y-auto rounded-xl bg-popover p-4 text-popover-foreground ring-1 ring-foreground/10 duration-150 outline-none data-open:animate-in data-open:fade-in-0 data-open:zoom-in-95 data-closed:animate-out data-closed:fade-out-0 data-closed:zoom-out-95"

export const MODAL_FOOTER_CLASS =
  "-mx-4 -mb-4 flex flex-col-reverse gap-2 rounded-b-xl border-t bg-muted/50 p-4 sm:flex-row sm:justify-end"

/**
 * A button that sits in a row of selects (header, toolbars) wears their flat field fill. Its hover is
 * repeated under `dark:` so it matches selects in both themes and stays flat while expanded.
 */
export const FIELD_BUTTON_CLASS = "rounded-sm border-transparent bg-field hover:bg-field-hover aria-expanded:bg-field dark:hover:bg-field-hover"

export type PositionerAlignKeys = "align" | "alignOffset" | "side" | "sideOffset"
