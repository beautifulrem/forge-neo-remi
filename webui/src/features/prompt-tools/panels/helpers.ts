/** Shared types, hooks, and pure helpers for prompt tools panels. */
import { useQueryClient } from "@tanstack/react-query"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { formatShortcut } from "@/app/commands"
import { failureText } from "@/features/errors/error-text"
import type { PromptKind } from "@/features/prompt-editor/facets"
import { t as translate } from "@/i18n"
import { promptToolsApi, type PromptToolsConfig, type TagSettings, toolKeys } from "../api"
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

export function useAddFavorite() {
  const { t } = useTranslation()
  const client = useQueryClient()
  return async (input: Parameters<typeof promptToolsApi.favorites.add>[0]) => {
    try {
      await promptToolsApi.favorites.add(input)
      await client.invalidateQueries({ queryKey: ["prompt-tools", "favorites"] })
      await client.invalidateQueries({ queryKey: toolKeys.collections })
      toast.success(t("Saved to favorites"))
    } catch (err) {
      toast.error(t("Could not save to favorites"), { description: failureText(err) })
    }
  }
}
