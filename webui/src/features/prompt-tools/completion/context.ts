/** Pure cursor-context detector for booru tags, extra networks, and wildcards. */
import type { CompletionMode } from "../api"

export type CompletionTarget = { mode: CompletionMode; query: string; from: number; to: number; wildcard?: string; prefix?: "@" }

const ARTIST_PREFIX = /^@(?=[\p{L}\p{N}])/u
const LOOKBACK = 400
const DELIMITERS = new Set([",", "\n", "(", ")", "[", "]", "{", "}", "|", "<", ">", ":"])
const NUMBER = /^-?(?:\d+\.?\d*|\.\d+)$/
const KEYWORDS = new Set(["BREAK", "AND"])
const NETWORK_PREFIXES: [RegExp, CompletionMode][] = [
  [/^(?:lora|lyco|l):/i, "lora"],
  [/^(?:e|embedding|ti):/i, "embedding"],
  [/^(?:c|chant):/i, "chant"],
]

function isEscaped(text: string, index: number): boolean {
  let slashes = 0
  for (let i = index - 1; i >= 0 && text[i] === "\\"; i--) slashes++
  return slashes % 2 === 1
}

function inComment(before: string): boolean {
  const open = before.lastIndexOf("/*")
  if (open >= 0 && before.indexOf("*/", open) < 0) return true
  return /\/\/|#/.test(before.slice(before.lastIndexOf("\n") + 1).replace(/\/\*[\s\S]*?\*\//g, ""))
}

export function completionTarget(doc: string, cursor: number, options: { wildcardWrap?: string } = {}): CompletionTarget | null {
  const start = Math.max(0, cursor - LOOKBACK)
  const before = doc.slice(start, cursor)
  const wrap = options.wildcardWrap ?? "__"
  if (inComment(before)) return null

  const escWrap = wrap.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
  const val = new RegExp(`(?:^|[\\s,(\\[{|])(${escWrap}([^\\s,_][^\\s,]*?)${escWrap})([^\\s,]*)$`).exec(before)
  if (val) return { mode: "wildcard-value", query: val[3]!, from: start + before.length - val[1]!.length - val[3]!.length, to: cursor, wildcard: val[2]! }
  const file = new RegExp(`(?:^|[\\s,(\\[{|])${escWrap}([^\\s,]*)$`).exec(before)
  if (file && !file[1]!.includes(wrap)) return { mode: "wildcard", query: file[1]!, from: cursor - file[1]!.length - wrap.length, to: cursor }

  const net = /<([^<>,\s]*)$/.exec(before)
  if (net) {
    const raw = net[1]!
    const from = cursor - raw.length - 1
    for (const [prefix, mode] of NETWORK_PREFIXES) {
      const m = prefix.exec(raw)
      if (m) {
        const query = raw.slice(m[0].length)
        return query.includes(":") ? null : { mode, query, from, to: cursor }
      }
    }
    if (raw.includes(":")) return null
    const typing = raw.length > 0 && ["lora", "lyco", "chant", "embedding"].some((w) => w.startsWith(raw.toLowerCase()) && raw.length < w.length)
    return { mode: "network", query: typing ? "" : raw, from, to: cursor }
  }

  let i = before.length
  while (i > 0 && !(DELIMITERS.has(before[i - 1]!) && !isEscaped(before, i - 1))) i--
  const closed = before.lastIndexOf("*/")
  if (closed >= i) i = closed + 2
  let word = before.slice(i)
  const leading = word.length - word.trimStart().length
  word = word.trimStart()
  if (!word || NUMBER.test(word.trim()) || KEYWORDS.has(word.trim())) return null
  const skip = /^(?:BREAK|AND)\s+/.exec(word)?.[0].length ?? 0
  word = word.slice(skip)
  if (!word.trim()) return null
  const from = start + i + leading + skip
  return ARTIST_PREFIX.test(word) ? { mode: "tag", query: word.slice(1), from, to: cursor, prefix: "@" } : { mode: "tag", query: word, from, to: cursor }
}

export function tokenEnd(doc: string, target: CompletionTarget): number {
  let end = target.to
  if (target.mode === "tag" || target.mode === "wildcard-value") {
    while (end < doc.length && !(DELIMITERS.has(doc[end]!) && !isEscaped(doc, end))) end++
    while (end > target.to && /\s/.test(doc[end - 1]!)) end--
    return end
  }
  const re = target.mode === "wildcard" ? /[^\s,]/ : /[^<>,\s]/
  while (end < doc.length && re.test(doc[end]!)) end++
  return target.mode !== "wildcard" && doc[end] === ">" ? end + 1 : end
}
