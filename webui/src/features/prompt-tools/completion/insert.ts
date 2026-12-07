/** Pure insertion formatter for accepted tag, LoRA, embedding, chant, and wildcard completions. */
import type { CompletionItem, TagSettings } from "../api"
import type { CompletionTarget } from "./context"

export type InsertSettings = Pick<
  TagSettings,
  | "replace_underscores" | "underscore_exclusions" | "escape_parentheses"
  | "append_comma" | "append_space" | "always_space_at_end"
  | "keywords" | "keyword_location" | "artist_prefix" | "source"
  | "network_separator" | "default_weight" | "wildcard_mode"
>

export type Change = { from: number; to: number; insert: string }
export type Insertion = { changes: Change[]; cursor: number; reopen: boolean }

export const formatWeight = (weight: number) => String(Math.round(weight * 1000) / 1000)

export function tagText(item: Pick<CompletionItem, "text" | "type" | "category">, settings: InsertSettings, typedPrefix?: "@"): string {
  let text = item.text
  if (settings.replace_underscores && !settings.underscore_exclusions.includes(text)) text = text.replaceAll("_", " ")
  if (settings.escape_parentheses && (item.type === "tag" || item.type === "extra")) text = text.replace(/(?<!\\)([()[\]])/g, "\\$1")
  const artist = item.type === "tag" && item.category === 1 && settings.source !== "derpibooru"
  if (artist && ((settings.artist_prefix && settings.source !== "e621") || typedPrefix === "@") && !text.startsWith("@")) text = `@${text}`
  return text
}

export function separatorAfter(following: string, settings: InsertSettings): string {
  const next = following.trimStart()[0]
  if (next !== undefined && /[,)\]}>|:]/.test(next)) return ""
  let sep = (settings.append_comma ? "," : "") + (settings.append_space || (settings.always_space_at_end && next === undefined) ? " " : "")
  if (next !== undefined && /^\s/.test(following)) sep = sep.trimEnd()
  return sep
}

export function nextWildcardLevel(name: string, typed: string, mode: string, common?: string): string {
  if (mode === "Always fully" || !name.includes("/")) return name
  if (mode === "To first difference") return common && common.length > typed.length && common.length < name.length ? common : name
  const at = name.toLowerCase().startsWith(typed.toLowerCase()) ? typed.length : 0
  const slash = name.indexOf("/", at)
  return slash >= 0 && slash < name.length - 1 ? name.slice(0, slash + 1) : name
}

export function commonPrefix(names: readonly string[]): string {
  if (!names.length) return ""
  let prefix = names[0]!
  for (const name of names.slice(1)) {
    let i = 0
    while (i < prefix.length && i < name.length && prefix[i] === name[i]) i++
    prefix = prefix.slice(0, i)
  }
  return prefix
}

type InsertInput = { doc: string; target: CompletionTarget; to: number; item: CompletionItem; settings: InsertSettings; key: "Tab" | "Enter" | null; common?: string; wrap?: string }

export function insertion({ doc, target, to, item, settings, key, common, wrap = "__" }: InsertInput): Insertion {
  const from = target.from
  const following = doc.slice(to)
  const simple = (text: string, reopen = false): Insertion => ({ changes: [{ from, to, insert: text }], cursor: from + text.length, reopen })

  if (item.type === "wildcard") {
    const name = key === "Tab" ? nextWildcardLevel(item.text, target.query, settings.wildcard_mode, common) : item.text
    return simple(name !== item.text ? `${wrap}${name}` : `${wrap}${name}${wrap}`, true)
  }
  if (item.type === "lora") {
    const tag = `<lora:${item.text}:${formatWeight(item.weight ?? settings.default_weight)}>`
    const sep = !following.length || /^[\s,]/.test(following) ? "" : settings.network_separator || " "
    const kw = settings.keywords && item.keywords && !doc.includes(item.keywords) ? item.keywords : null
    if (!kw) return simple(tag + sep)
    if (settings.keyword_location === "Before LORA/LyCO") return simple(`${kw}, ${tag}${sep}`)
    if (settings.keyword_location === "After LORA/LyCO") return simple(`${tag} ${kw}${following.trimStart().startsWith(",") || !following.length ? "" : ", "}`)
    const text = tag + sep
    if (settings.keyword_location === "End of prompt") {
      const base = (doc.slice(0, from) + text + following).trimEnd()
      const final = base + (base ? (base.endsWith(",") ? " " : ", ") : "") + kw
      const changeFrom = Math.min(from, base.length)
      return { changes: [{ from: changeFrom, to: doc.length, insert: final.slice(changeFrom) }], cursor: Math.min(from + text.length, base.length), reopen: false }
    }
    return from === 0
      ? { changes: [{ from: 0, to, insert: `${kw}, ${text}` }], cursor: kw.length + 2 + text.length, reopen: false }
      : { changes: [{ from: 0, to: 0, insert: `${kw}, ` }, { from, to, insert: text }], cursor: from + kw.length + 2 + text.length, reopen: false }
  }
  const inserted = item.type === "embedding" || item.type === "chant" || item.type === "wildcard-value" ? item.text : tagText(item, settings, target.prefix)
  return simple(inserted + separatorAfter(following, settings))
}
