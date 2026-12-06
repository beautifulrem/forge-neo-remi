/** Global keyboard shortcut, staging-key, and clipboard paste listeners for `EditorBody`. */
import { type RefObject, useEffect, useRef } from "react"
import { isMac } from "@/lib/platform"
import { type Command, commandFor, isHovered, isTyping, takesEnter } from "../core/shortcuts"
import type { Interaction, InteractionContext } from "../engine/interaction"
import { type StagedCandidate, useCanvasStaging } from "../state/staging"

/** Popups that portal outside the editor and handle their own keys. */
const POPUPS = '[data-slot="popover-content"], [role="dialog"], [role="alertdialog"], [role="menu"], [role="listbox"]'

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
    // The editor takes the keys while the pointer is over it or focus is in it. Pointer
    // enter alone misses an editor that mounts under a resting pointer (e.g. after "Send
    // to"), so any pointer move or press inside counts too, and so does :hover.
    const isActive = () => {
      const root = rootRef.current
      return Boolean(root && (hoveredRef.current || isHovered(root) || root.contains(document.activeElement)))
    }
    const reset = () => {
      adjustKeyRef.current = null
      interactionRef.current?.setSpace(false)
      interactionRef.current?.setShift(false)
    }
    // A key pressed in a popup outside the editor (its Layers popover, portaled to the body) is the
    // popup's: an arrow on its buttons, Escape that closes it, Space that presses a button. The
    // dialog of the maximised editor holds the editor: its keys stay the editor's. A popup closing
    // (Base UI's data-closed while it fades out) still holds the focus but no longer its keys.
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
        if (event.key === "ArrowLeft") {
          event.preventDefault()
          useCanvasStaging.getState().prev(docKey)
          return
        }
        if (event.key === "ArrowRight") {
          event.preventDefault()
          useCanvasStaging.getState().next(docKey)
          return
        }
        if (event.key === "Enter") {
          // a focused button (Discard candidate, Remove image…) does its own thing; a busy editor
          // (loading, uploading) waits, as the bar's disabled Accept does
          if (takesEnter(event.target) || latest.current.busy) return
          const picked = activeStaging.candidates[activeStaging.index]
          if (picked) {
            event.preventDefault()
            latest.current.onAcceptStaged(picked)
          }
          return
        }
        if (event.key === "Escape") {
          // what the staging bar's "Discard candidate" (Esc) says: this one, not all of them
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
      const files = Array.from(event.clipboardData?.files ?? []).filter((file) => file.type.startsWith("image/"))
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
