"use client"

/**
 * Popover with shadcn's API whose implementation (Base UI Popover,
 * `popover-impl.tsx`) loads on demand: the trigger is rendered here, a
 * button announced as opening a dialog, and the popover code is fetched when
 * the pointer enters it, it gets focus or the popover opens (docs/remi-webui/frontend.md,
 * "Performance").
 */
import * as React from "react"
import { lazyModule } from "@/lib/lazy-module"
import { createLazyPopup } from "./lazy-popup"
import type * as Impl from "./popover-impl"

type Module = typeof Impl

const implementation = lazyModule<Module>(() => import("./popover-impl"))

const {
  Root: Popover,
  Trigger: PopoverTrigger,
  Content: PopoverContent,
} = createLazyPopup<
  Module,
  React.ComponentProps<Module["Popover"]>,
  React.ComponentProps<Module["PopoverTrigger"]>,
  React.ComponentProps<Module["PopoverContent"]>
>({
  name: "Popover",
  triggerName: "PopoverTrigger",
  contentName: "PopoverContent",
  triggerSlot: "popover-trigger",
  hasPopup: "dialog",
  implementation,
  pick: (module) => ({ Root: module.Popover, Content: module.PopoverContent }),
})

export { Popover, PopoverContent, PopoverTrigger }
