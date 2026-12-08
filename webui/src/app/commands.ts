/**
 * Command registry for the palette. The shell registers navigation and
 * appearance commands; pages and widgets add their own with
 * `useRegisterCommands` while mounted.
 */
import { type ComponentProps, type ComponentType, useEffect } from "react"
import type { IconComponent } from "@/components/icons"
import { create } from "zustand"
import { isTyping } from "@/lib/keyboard"
import { modalOpen } from "@/lib/modal-open"
import { isMac } from "@/lib/platform"

export type Command = {
  id: string
  /** English label; translated when rendered. */
  label: string
  /** English group heading. */
  group: string
  icon?: ComponentType<ComponentProps<IconComponent>>
  /** Extra search terms (not shown). */
  keywords?: string[]
  /** Display-only shortcut hint, e.g. "Mod+Enter". */
  shortcut?: string
  run: () => void
}

type CommandState = {
  sources: Record<string, readonly Command[]>
  palette: boolean
  /** True once the palette has been opened (its chunk stays mounted afterwards). */
  paletteLoaded: boolean
  setPalette: (open: boolean) => void
  register: (source: string, commands: readonly Command[]) => void
  unregister: (source: string) => void
}

export const useCommands = create<CommandState>()((set) => ({
  sources: {},
  palette: false,
  paletteLoaded: false,
  setPalette: (palette) => set((s) => ({ palette, paletteLoaded: s.paletteLoaded || palette })),
  register: (source, commands) => set((s) => ({ sources: { ...s.sources, [source]: commands } })),
  unregister: (source) =>
    set((s) => {
      const { [source]: _removed, ...rest } = s.sources
      return { sources: rest }
    }),
}))

/** Registers `commands` under `source` for the lifetime of the calling component. */
export function useRegisterCommands(source: string, commands: readonly Command[]) {
  useEffect(() => {
    const { register, unregister } = useCommands.getState()
    register(source, commands)
    return () => unregister(source)
  }, [source, commands])
}

/**
 * Whether `event` is Mod+K, the command palette: ⌘K on macOS, Ctrl+K elsewhere. On macOS Ctrl+K
 * is a text field's "delete to the end of the line" (and the prompt editor's), so it is left to
 * them; a key a field already handled is left alone too.
 */
export function isPaletteKey(event: Pick<KeyboardEvent, "key" | "metaKey" | "ctrlKey" | "altKey" | "defaultPrevented">, mac = isMac()): boolean {
  if (event.defaultPrevented || event.altKey || event.key.toLowerCase() !== "k") return false
  return mac ? event.metaKey && !event.ctrlKey : event.ctrlKey && !event.metaKey
}

/** "Mod+K" → "⌘K" on macOS, "Ctrl+K" elsewhere. */
export function formatShortcut(shortcut: string): string {
  if (!isMac()) return shortcut.replace("Mod", "Ctrl")
  return shortcut
    .replace("Mod+", "⌘")
    .replace("Alt+", "⌥")
    .replace("Shift+", "⇧")
    .replace("Ctrl+", "⌃")
}

/** The header element pages portal into (see header-slot.tsx). */
export const useHeaderSlotTarget = create<{ element: HTMLElement | null; setElement: (element: HTMLElement | null) => void }>()((set) => ({
  element: null,
  setElement: (element) => set({ element }),
}))

/** Whether the keyboard shortcuts dialog is open. */
export const useShortcutsHelp = create<{ open: boolean; loaded: boolean; setOpen: (open: boolean) => void }>()((set) => ({
  open: false,
  loaded: false,
  setOpen: (open) => set((s) => ({ open, loaded: s.loaded || open })),
}))

/** "?" outside text fields and modal dialogs opens the shortcuts dialog unless another handler consumes it. */
export function onShortcutsKey(event: KeyboardEvent) {
  if (event.key !== "?" || event.ctrlKey || event.metaKey || event.altKey || event.repeat || isTyping(event.target) || modalOpen()) return
  setTimeout(() => {
    if (!event.defaultPrevented) useShortcutsHelp.getState().setOpen(true)
  })
}
