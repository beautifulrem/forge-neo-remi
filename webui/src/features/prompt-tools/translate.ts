/** Translation helpers for non-English prompt tags and tag-view translations. */
import { queryClient } from "@/api/queries"
import { promptToolsApi } from "./api"
import { displayText, parsePrompt, setChipTexts } from "./chips/parse"

const FOREIGN = /[぀-ヿ㐀-䶿一-鿿가-힯豈-﫿]/

export const isForeign = (text: string) => FOREIGN.test(text)
export const escapeBrackets = (text: string) => text.replace(/(?<!\\)([()[\]])/g, "\\$1")

export function promptFromTranslation(text: string): string {
  return text
    .trim()
    .replace(/[.。]+$/, "")
    .split(/\s*[,，、;；\n]+\s*/)
    .map((p) => escapeBrackets(p.replace(/\s+/g, " ").replace(/\b(AND|BREAK)\b/g, (w) => w.toLowerCase()).trim()))
    .filter(Boolean)
    .join(", ")
}

export async function translatePromptToEnglish(value: string): Promise<{ text: string; translated: number }> {
  const doc = parsePrompt(value)
  const targets = doc.chips.flatMap((c, index) => (c.kind === "tag" && isForeign(c.text) ? [{ index, text: displayText(c.text) }] : []))
  if (!targets.length) return { text: value, translated: 0 }
  const { translations } = await promptToolsApi.translate(targets.map((t) => t.text), "en")
  const edits = targets.flatMap((t, i) => {
    const out = translations[i] ? promptFromTranslation(translations[i]) : ""
    return out ? [{ index: t.index, text: out }] : []
  })
  return edits.length ? { text: setChipTexts(doc, edits), translated: edits.length } : { text: value, translated: 0 }
}

export const translatedKey = (language: string) => ["prompt-tools", "translated", language] as const
export const translatedTags = (language: string) => queryClient.getQueryData<Record<string, string>>(translatedKey(language)) ?? {}

export async function translateTags(texts: string[], language: string): Promise<number> {
  const known = translatedTags(language)
  const missing = [...new Set(texts.map(displayText).filter((s) => s.trim() && !isForeign(s) && !(s in known)))]
  if (!missing.length) return 0
  const { translations } = await promptToolsApi.translate(missing, language)
  const found: Record<string, string> = {}
  missing.forEach((s, i) => { if (translations[i]) found[s] = translations[i] })
  queryClient.setQueryData(translatedKey(language), { ...translatedTags(language), ...found })
  return Object.keys(found).length
}
