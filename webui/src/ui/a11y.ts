import type { TFunction } from "i18next"
import { formatShortcut } from "@/app/commands"

/** ids of a field's help texts, for aria-describedby / aria-labelledby. */
export const labelId = (id: string) => `${id}-label`
export const infoTextId = (id: string) => `${id}-info`
export const errorTextId = (id: string) => `${id}-error`
export const hintTextId = (id: string) => `${id}-tooltip`

/** The id of a field's hint (tooltip) text when it has one: an `extra` id for `describedBy`. */
export const hintRef = (id: string, hint?: string | null) => (hint ? hintTextId(id) : undefined)

/** aria-describedby of a field's control: its info and error texts, plus `extra` ids. */
export function describedBy(id: string, info?: string | null, error?: string | null, ...extra: (string | undefined)[]) {
  const ids = [...extra, info ? infoTextId(id) : undefined, error ? errorTextId(id) : undefined].filter(Boolean)
  return ids.length > 0 ? ids.join(" ") : undefined
}

export const SHORTCUT_PLACEHOLDERS = {
  generate: formatShortcut("Mod+Enter"),
  skip: formatShortcut("Alt+Enter"),
  interrupt: "Esc",
} as const

const SHORTCUT_MARK = "\u0001"

/** Translates placeholder with shortcut tokens; omits shortcut-bearing lines on touch-only devices. */
export function placeholderText(t: TFunction, placeholder: string | null | undefined, keyboardHints = true): string | undefined {
  if (!placeholder) return undefined
  const full = t(placeholder, SHORTCUT_PLACEHOLDERS)
  if (keyboardHints) return full
  const lines = t(placeholder, { generate: SHORTCUT_MARK, skip: SHORTCUT_MARK, interrupt: SHORTCUT_MARK })
    .split("\n")
    .filter((line) => !line.includes(SHORTCUT_MARK))
  return lines.length > 0 ? lines.join("\n") : full
}
