/** Tag category colours, localized names, and compact post counts. */
import { i18n, t } from "@/i18n"

type Hue = number | "neutral"
const DANBOORU: Record<number, Hue> = { [-1]: 25, 0: 235, 1: 20, 3: 305, 4: 145, 5: 60 }
const FAMILIES: Record<string, Record<number, Hue>> = {
  danbooru: DANBOORU,
  e621: { [-1]: 25, 0: 235, 1: 85, 3: 305, 4: 145, 5: 35, 6: 25, 7: "neutral", 8: 170 },
  derpibooru: { [-1]: 25, 0: 140, 1: 100, 3: 45, 4: 330, 5: 250, 6: "neutral", 7: 210, 8: 280, 9: 20, 10: 70, 11: 345 },
  merged: { ...DANBOORU, 6: 25, 7: 235, 8: 85, 9: 85, 10: 305, 11: 145, 12: 35, 14: "neutral", 15: 170 },
}

const hueOf = (source: string, category: number | null | undefined): Hue | undefined =>
  category === null || category === undefined ? undefined : (FAMILIES[source] ?? DANBOORU)[category]

export function categoryColor(source: string, category: number | null | undefined): string | null {
  const hue = hueOf(source, category)
  return hue === undefined ? null : hue === "neutral" ? "var(--muted-foreground)" : `light-dark(oklch(0.52 0.15 ${hue}), oklch(0.78 0.12 ${hue}))`
}

/** Class colouring a CodeMirror completion label (rules generated in `PromptEditor.tsx`). */
export function categoryClass(source: string, category: number | null | undefined): string {
  const hue = hueOf(source, category)
  return hue === undefined ? "" : hue === "neutral" ? "[&_.cm-completionLabel]:text-muted-foreground" : `cm-cat-${hue}`
}

const CATEGORY_NAMES: Record<string, Record<number, string>> = {
  danbooru: { 0: "General", 1: "Artist", 3: "Copyright", 4: "Character", 5: "Meta" },
  e621: { 0: "General", 1: "Artist", 3: "Copyright", 4: "Character", 5: "Species", 6: "Invalid", 7: "Meta", 8: "Lore" },
  merged: { 0: "General", 1: "Artist", 3: "Copyright", 4: "Character", 5: "Meta", 7: "General", 8: "Artist", 10: "Copyright", 11: "Character", 12: "Species", 14: "Meta", 15: "Lore" },
  derpibooru: { 0: "General", 1: "Official content", 3: "Species", 4: "OC", 5: "Rating", 6: "Body type", 7: "Character", 8: "Origin", 9: "Error", 10: "Spoiler", 11: "Fan content" },
}

export function categoryName(source: string, category: number | null | undefined, language = i18n.language): string | null {
  if (category === null || category === undefined) return null
  const table = CATEGORY_NAMES[source] ?? CATEGORY_NAMES.danbooru!
  return table[category] ? t(CATEGORY_NAMES[source in CATEGORY_NAMES ? source : "danbooru"]![category]!, { lng: language }) : null
}

const compactFormats = new Map<string, Intl.NumberFormat>()

export function compactCount(count: number, language = i18n.language): string {
  let fmt = compactFormats.get(language)
  if (!fmt) compactFormats.set(language, (fmt = new Intl.NumberFormat(language, { notation: "compact" })))
  return fmt.format(count)
}
