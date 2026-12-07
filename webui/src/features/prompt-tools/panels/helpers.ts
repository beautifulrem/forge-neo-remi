/** Shared types and pure helpers for prompt tools panels. */
import { toast } from "sonner"
import { formatShortcut } from "@/app/commands"
import type { PromptKind } from "@/features/prompt-editor/facets"
import { t as translate } from "@/i18n"
import type { PromptToolsConfig, TagSettings } from "../api"
import { tagText } from "../completion/insert"

export type PanelProps = {
  value: string
  setValue: (value: string) => void
  kind: PromptKind
  label: string
  disabled: boolean
  config: PromptToolsConfig
  close: () => void
}

export function timeAgo(seconds: number, locale: string, now = Date.now()): string {
  const diff = seconds - now / 1000
  const fmt = new Intl.RelativeTimeFormat(locale, { numeric: "auto" })
  const round = (v: number) => Math.sign(v) * Math.round(Math.abs(v))
  for (const [size, limit, unit] of [[1, 60, "second"], [60, 60, "minute"], [3600, 24, "hour"]] as const) {
    const value = round(diff / size)
    if (Math.abs(value) < limit) return fmt.format(value, unit)
  }
  const midnight = (ms: number) => new Date(ms).setHours(0, 0, 0, 0)
  const days = round((midnight(seconds * 1000) - midnight(now)) / 86_400_000)
  if (Math.abs(days) < 7) return fmt.format(days, "day")
  if (Math.abs(days) < 30) return fmt.format(round(days / 7), "week")
  const months = round(days / 30.44)
  return Math.abs(months) < 12 ? fmt.format(months, "month") : fmt.format(round(days / 365.25), "year")
}

export function appendText(current: string, text: string): string {
  const head = current.replace(/[\s,]+$/, "")
  const added = text.trim()
  return !head ? added : !added ? current : `${head}, ${added}`
}

export const groupTagText = (tag: string, settings: TagSettings) => tagText({ text: tag, type: "tag", category: null }, settings)

export function notifyPromptReplaced() {
  toast.success(translate("Prompt replaced"), { description: translate("Undo with {{keys}} in the editor.", { keys: formatShortcut("Mod+Z") }) })
}
