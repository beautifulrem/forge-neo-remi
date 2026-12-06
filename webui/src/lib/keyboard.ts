/** Whether a key event comes from an editable text control (global shortcuts stay out of typing). */
export function isTyping(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false
  if (target.isContentEditable) return true
  if (target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement) return true
  if (target instanceof HTMLInputElement) return !["button", "checkbox", "radio", "range", "color", "file", "submit", "reset"].includes(target.type)
  return Boolean(target.closest("[contenteditable=true], .cm-editor"))
}
