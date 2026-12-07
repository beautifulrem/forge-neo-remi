/** Editor UI hooks and a11y helpers: hotkeys, toolbar keyboard nav, and selective document subscriptions. */
import { type KeyboardEvent as ReactKeyboardEvent, type RefObject, useEffect, useRef, useSyncExternalStore } from "react"
import { isMac } from "@/lib/platform"
import { type Command, commandFor, isHovered, isTyping, takesEnter } from "../core/shortcuts"
import type { EditorDocument } from "../engine/document"
import type { Interaction, InteractionContext } from "../engine/interaction"
import { type StagedCandidate, useCanvasStaging } from "../state/staging"

const ARIA_KEYS: Record<string, string> = { "⌘": "Meta", Ctrl: "Control", "⇧": "Shift", "−": "Minus", "-": "Minus", "+": "Plus", " ": "Space" }
const POPUPS = '[data-slot="popover-content"], [role="dialog"], [role="alertdialog"], [role="menu"], [role="listbox"]'

export function ariaKeyShortcuts(keys: readonly string[] | undefined): string | undefined {
  return keys && keys.length > 0 ? keys.map((k) => ARIA_KEYS[k] ?? k).join("+") : undefined
}

export function toolbarKeys(orientation: "horizontal" | "vertical") {
  const prev = orientation === "vertical" ? "ArrowUp" : "ArrowLeft"
  const next = orientation === "vertical" ? "ArrowDown" : "ArrowRight"
  return (event: ReactKeyboardEvent<HTMLElement>) => {
    if (![prev, next, "Home", "End"].includes(event.key) || event.altKey || event.ctrlKey || event.metaKey) return
    const target = event.target as HTMLElement
    if (target.closest("[role=slider], input, textarea, [contenteditable=true]")) return
    const items = Array.from(event.currentTarget.querySelectorAll<HTMLElement>("button:not([disabled])")).filter((el) => el.checkVisibility?.() ?? true)
    const index = items.indexOf(target.closest("button") as HTMLElement)
    if (index < 0 || items.length === 0) return
    event.preventDefault()
    const to = event.key === "Home" ? 0 : event.key === "End" ? items.length - 1 : (index + (event.key === next ? 1 : -1) + items.length) % items.length
    items[to]?.focus()
  }
}

export function useDocValue<T extends string | number | boolean | null>(doc: EditorDocument, select: (doc: EditorDocument) => T): T {
  return useSyncExternalStore((listener) => doc.subscribe(listener), () => select(doc))
}

export function useLayerPending(doc: EditorDocument, key: string | null): boolean {
  return useSyncExternalStore(
    (listener) => {
      let unsync = () => {}
      let bound: unknown = null
      const rebind = () => {
        const sync = key ? doc.layer(key)?.sync : undefined
        if ((sync ?? null) === bound) return
        unsync()
        bound = sync ?? null
        unsync = sync ? sync.subscribe(listener) : () => {}
      }
      rebind()
      const undoc = doc.subscribe(() => {
        rebind()
        listener()
      })
      return () => {
        undoc()
        unsync()
      }
    },
    () => Boolean(key && doc.layer(key)?.sync.pending),
  )
}

type HotkeysState = {
  docKey: string
  busy: boolean
  noUpload?: boolean
  onFiles: (files: File[]) => void
  onCommand: (command: Command) => void
  onAcceptStaged: (candidate: StagedCandidate) => void
}

export function useEditorHotkeys(
  rootRef: RefObject<HTMLDivElement | null>,
  hoveredRef: RefObject<boolean>,
  interactionRef: RefObject<Interaction | null>,
  adjustKeyRef: RefObject<InteractionContext["adjust"]>,
  state: HotkeysState,
) {
  const latest = useRef(state)
  useEffect(() => {
    latest.current = state
  })

  useEffect(() => {
    const isActive = () => {
      const root = rootRef.current
      return Boolean(root && (hoveredRef.current || isHovered(root) || root.contains(document.activeElement)))
    }
    const reset = () => {
      adjustKeyRef.current = null
      interactionRef.current?.setSpace(false)
      interactionRef.current?.setShift(false)
    }
    const inPopupOutside = (target: EventTarget | null) => {
      const popup = target instanceof Element ? target.closest(POPUPS) : null
      return popup !== null && !popup.contains(rootRef.current) && !popup.hasAttribute("data-closed")
    }
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented || !isActive() || isTyping(event.target) || inPopupOutside(event.target)) return
      if (event.code === "Space") {
        event.preventDefault()
        interactionRef.current?.setSpace(true)
        return
      }
      if (event.key === "Shift") interactionRef.current?.setShift(true)
      const plain = !event.ctrlKey && !event.metaKey && !event.altKey
      if (plain && (event.code === "KeyW" || event.code === "KeyA" || event.code === "KeyS")) {
        adjustKeyRef.current = event.code === "KeyW" ? "size" : event.code === "KeyA" ? "opacity" : "softness"
        return
      }
      if (event.repeat && event.key !== "[" && event.key !== "]") return
      const docKey = latest.current.docKey
      const activeStaging = useCanvasStaging.getState().sessions[docKey]
      if (activeStaging && activeStaging.candidates.length > 0 && plain) {
        if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
          event.preventDefault()
          useCanvasStaging.getState()[event.key === "ArrowLeft" ? "prev" : "next"](docKey)
          return
        }
        if (event.key === "Enter") {
          if (takesEnter(event.target) || latest.current.busy) return
          const picked = activeStaging.candidates[activeStaging.index]
          if (picked) {
            event.preventDefault()
            latest.current.onAcceptStaged(picked)
          }
          return
        }
        if (event.key === "Escape") {
          event.preventDefault()
          useCanvasStaging.getState().discardCurrent(docKey)
          return
        }
      }
      const command = commandFor(event, isMac())
      if (!command) return
      event.preventDefault()
      latest.current.onCommand(command)
    }
    const onKeyUp = (event: KeyboardEvent) => {
      if (event.code === "Space") interactionRef.current?.setSpace(false)
      if (event.key === "Shift") interactionRef.current?.setShift(false)
      if (event.code === "KeyW" || event.code === "KeyA" || event.code === "KeyS") adjustKeyRef.current = null
    }
    const onPaste = (event: ClipboardEvent) => {
      if (latest.current.noUpload || !isActive() || isTyping(event.target)) return
      const files = Array.from(event.clipboardData?.files ?? []).filter((f) => f.type.startsWith("image/"))
      if (files.length === 0) return
      event.preventDefault()
      latest.current.onFiles(files)
    }
    window.addEventListener("keydown", onKeyDown)
    window.addEventListener("keyup", onKeyUp)
    window.addEventListener("blur", reset)
    window.addEventListener("paste", onPaste)
    return () => {
      window.removeEventListener("keydown", onKeyDown)
      window.removeEventListener("keyup", onKeyUp)
      window.removeEventListener("blur", reset)
      window.removeEventListener("paste", onPaste)
    }
  }, [rootRef, hoveredRef, interactionRef, adjustKeyRef])
}
