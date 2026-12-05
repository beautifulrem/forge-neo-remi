"use client"

/**
 * Dropdown menu with shadcn's API whose implementation (Base UI Menu,
 * `dropdown-menu-impl.tsx`) loads on demand: the trigger is rendered here, a
 * button announced as a menu button, and the menu code is fetched when the
 * pointer enters it, it gets focus or the menu opens (docs/remi-webui/frontend.md,
 * "Performance"). Menu parts render inside the content once loaded.
 */
import * as React from "react"
import { cn } from "cn"
import { lazyModule } from "@/lib/lazy-module"
import type * as Impl from "./dropdown-menu-impl"
import { createLazyPopup } from "./lazy-popup"

type Module = typeof Impl

/** The menu implementation, fetched on intent (again after a failed fetch). */
const implementation = lazyModule<Module>(() => import("./dropdown-menu-impl"))

const {
  Root: DropdownMenu,
  Trigger: DropdownMenuTrigger,
  Content: DropdownMenuContent,
} = createLazyPopup<
  Module,
  React.ComponentProps<Module["DropdownMenu"]>,
  React.ComponentProps<Module["DropdownMenuTrigger"]>,
  React.ComponentProps<Module["DropdownMenuContent"]>
>({
  name: "DropdownMenu",
  triggerName: "DropdownMenuTrigger",
  contentName: "DropdownMenuContent",
  triggerSlot: "dropdown-menu-trigger",
  hasPopup: "menu",
  withTriggerId: true,
  openOnArrowKey: true,
  implementation,
  pick: (module) => ({ Root: module.DropdownMenu, Content: module.DropdownMenuContent }),
})

/** A menu part that renders the implementation's (it only renders inside an open menu). */
function deferred<K extends keyof Module>(name: K): Module[K] {
  function Part(props: Record<string, unknown>) {
    const module = implementation.useModule()
    if (!module) return null
    const Component = module[name] as unknown as React.ComponentType<Record<string, unknown>>
    return <Component {...props} />
  }
  Part.displayName = name
  return Part as unknown as Module[K]
}

const DropdownMenuGroup = deferred("DropdownMenuGroup")
const DropdownMenuLabel = deferred("DropdownMenuLabel")
const DropdownMenuItem = deferred("DropdownMenuItem")
const DropdownMenuCheckboxItem = deferred("DropdownMenuCheckboxItem")
const DropdownMenuRadioGroup = deferred("DropdownMenuRadioGroup")
const DropdownMenuRadioItem = deferred("DropdownMenuRadioItem")
const DropdownMenuSeparator = deferred("DropdownMenuSeparator")
const DropdownMenuSub = deferred("DropdownMenuSub")
const DropdownMenuSubTrigger = deferred("DropdownMenuSubTrigger")
const DropdownMenuSubContent = deferred("DropdownMenuSubContent")

function DropdownMenuShortcut({ className, ...props }: React.ComponentProps<"span">) {
  return (
    <span
      data-slot="dropdown-menu-shortcut"
      className={cn("ml-auto text-xs tracking-widest text-muted-foreground group-focus/dropdown-menu-item:text-accent-foreground", className)}
      {...props}
    />
  )
}

export {
  DropdownMenu,
  DropdownMenuTrigger,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuLabel,
  DropdownMenuItem,
  DropdownMenuCheckboxItem,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuShortcut,
  DropdownMenuSub,
  DropdownMenuSubTrigger,
  DropdownMenuSubContent,
}
