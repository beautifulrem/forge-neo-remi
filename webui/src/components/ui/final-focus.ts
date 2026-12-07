/** Returns focus to a menu trigger on close unless a dialog opened inside has taken focus. */
export function finalFocus(trigger: HTMLElement | null, popupId: string): () => HTMLElement | boolean {
  return () => {
    const active = document.activeElement
    const ours = active === null || active === document.body || active === trigger || Boolean(document.getElementById(popupId)?.contains(active) || active.closest("[role=menu]"))
    return ours ? (trigger ?? true) : false
  }
}
