/**
 * Shared trigger/focus helpers for on-demand popups (`dropdown-menu.tsx`,
 * `popover.tsx`, `select.tsx`): returning focus to the trigger unless a dialog
 * opened from inside has taken it, detecting outside presses on the trigger,
 * and forwarding multiple refs onto a trigger element.
 */
import * as React from "react"

export function finalFocus(trigger: HTMLElement | null, popupId: string): () => HTMLElement | boolean {
  return () => {
    const active = document.activeElement
    // still the popup's (or nobody's): on a submenu, an item, the trigger or the page
    const ours = active === null || active === document.body || active === trigger || Boolean(document.getElementById(popupId)?.contains(active) || active.closest("[role=menu]"))
    return ours ? (trigger ?? true) : false
  }
}

/** Whether a pointer event happened over `element` (an outside press that landed on the popup's own trigger). */
export function pressedOn(element: HTMLElement | null, event: Event | undefined): boolean {
  if (!element || !event || !("clientX" in event)) return false
  const { clientX: x, clientY: y } = event as MouseEvent
  const rect = element.getBoundingClientRect()
  return x >= rect.left && x <= rect.right && y >= rect.top && y <= rect.bottom
}

/** Hands `node` to a callback ref or a ref object. */
export function setRef<T>(ref: React.Ref<T> | undefined, node: T | null) {
  if (typeof ref === "function") ref(node)
  else if (ref) ref.current = node
}

/** One callback ref that sets every given ref (the popup's anchor, the consumer's, the render element's). */
export function useMergedRef<T>(first: React.Ref<T> | undefined, second: React.Ref<T> | undefined, third?: React.Ref<T>): React.RefCallback<T> {
  return React.useCallback(
    (node: T | null) => {
      setRef(first, node)
      setRef(second, node)
      setRef(third, node)
    },
    [first, second, third],
  )
}
