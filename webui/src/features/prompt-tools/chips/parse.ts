/** Lossless prompt chip parser and editor: `serializePrompt(parsePrompt(text)) === text`. */

export type ChipKind = "tag" | "network" | "keyword" | "wildcard" | "comment"
export type Chip = { raw: string; kind: ChipKind; text: string; weight: number; disabled: boolean; network?: string }
export type PromptDoc = { lead: string; chips: Chip[]; seps: string[]; tail: string }

const OPEN = "([{<"
const CLOSE = ")]}>"
const ATTENTION_STEP = 1.1
const WEIGHT_TAIL = /^([\s\S]*?):\s*(-?(?:\d+\.?\d*|\.\d+))\s*$/
const NETWORK = /^<([A-Za-z_][\w-]*):([^<>]*)>$/
const NUMBER = /^\s*-?(?:\d+\.?\d*|\.\d+)\s*$/
const KEYWORD = /^(?:BREAK|AND)$/
const WILDCARD = /^__[^\s,]+__$/

type Unit = { from: number; to: number; special?: "comment" | "keyword" }
const isSpace = (c: string | undefined) => c !== undefined && /\s/.test(c)
const isBoundary = (c: string | undefined) => c === undefined || isSpace(c) || c === ","
const endsWord = (s: string, j: number) => isBoundary(s[j]) || s[j] === "#" || s.startsWith("//", j) || s.startsWith("/*", j)

function units(text: string): Unit[] {
  const found: Unit[] = []
  let depth = 0
  let start = -1
  let last = -1
  const close = () => {
    if (start >= 0) found.push({ from: start, to: last + 1 })
    start = last = -1
  }
  for (let i = 0; i < text.length; ) {
    const c = text[i]!
    if (depth === 0 && text.startsWith("/*", i)) {
      close()
      const end = text.indexOf("*/", i + 2)
      const to = end < 0 ? text.length : end + 2
      found.push({ from: i, to, special: "comment" })
      i = to
      continue
    }
    if (c === "#" || text.startsWith("//", i)) {
      close()
      let to = text.indexOf("\n", i)
      if (to < 0) to = text.length
      while (to > i && isSpace(text[to - 1])) to--
      found.push({ from: i, to, special: "comment" })
      depth = 0
      i = to
      continue
    }
    if (depth === 0 && (text.startsWith("BREAK", i) || text.startsWith("AND", i))) {
      const word = text.startsWith("BREAK", i) ? "BREAK" : "AND"
      const prev = found.at(-1)
      const boundary = start < 0 ? (prev?.special === "comment" && prev.to === i) || isBoundary(text[i - 1]) : isSpace(text[i - 1])
      if (boundary && endsWord(text, i + word.length)) {
        close()
        found.push({ from: i, to: i + word.length, special: "keyword" })
        i += word.length
        continue
      }
    }
    if (c === "\\" && i + 1 < text.length && text[i + 1] !== "#" && !text.startsWith("//", i + 1)) {
      if (start < 0) start = i
      last = i + 1
      i += 2
      continue
    }
    if (depth === 0 && (c === "," || c === "\n")) {
      close()
      i++
      continue
    }
    if (OPEN.includes(c)) depth++
    else if (CLOSE.includes(c) && depth > 0) depth--
    if (!isSpace(c)) {
      if (start < 0) start = i
      last = i
    }
    i++
  }
  close()
  return found
}

function scanBrackets(text: string, from: number, chars?: string): number {
  let depth = 0
  for (let i = from; i < text.length; i++) {
    const c = text[i]!
    if (c === "\\") { i++; continue }
    if (OPEN.includes(c)) depth++
    else if (CLOSE.includes(c)) {
      depth--
      if (!chars && depth === 0) return i
    } else if (chars && depth === 0 && chars.includes(c)) return i
  }
  return -1
}

const round4 = (v: number) => Math.round(v * 10_000) / 10_000
const fmt2 = (v: number) => String(Math.round(v * 100) / 100)

function weighted(raw: string): Pick<Chip, "kind" | "text" | "weight" | "network"> {
  if (KEYWORD.test(raw)) return { kind: "keyword", text: raw, weight: 1 }
  const net = NETWORK.exec(raw)
  if (net) {
    const [name = "", first] = net[2]!.split(":")
    return { kind: "network", text: name, weight: first !== undefined && NUMBER.test(first) ? Number(first) : 1, network: net[1]!.toLowerCase() }
  }
  if (WILDCARD.test(raw)) return { kind: "wildcard", text: raw, weight: 1 }
  let text = raw
  let weight = 1
  for (;;) {
    if (text.startsWith("(") && scanBrackets(text, 0) === text.length - 1) {
      const inner = text.slice(1, -1)
      const explicit = WEIGHT_TAIL.exec(inner)
      if (explicit && scanBrackets(explicit[1]!, 0, ":") < 0) {
        weight *= Number(explicit[2])
        text = explicit[1]!.trim()
      } else {
        weight *= ATTENTION_STEP
        text = inner.trim()
      }
      continue
    }
    if (text.startsWith("[") && scanBrackets(text, 0) === text.length - 1 && scanBrackets(text.slice(1, -1), 0, ":|") < 0) {
      weight /= ATTENTION_STEP
      text = text.slice(1, -1).trim()
      continue
    }
    break
  }
  return { kind: "tag", text, weight: round4(weight) }
}

function commentParts(raw: string): { lead: string; body: string; trail: string } {
  const inner = raw.startsWith("/*") ? raw.slice(2, raw.endsWith("*/") && raw.length >= 4 ? -2 : undefined) : raw
  const lead = /^[\s,]*/.exec(inner)![0]
  const rest = inner.slice(lead.length)
  const trail = /[\s,]*$/.exec(rest)![0]
  return { lead, body: rest.slice(0, rest.length - trail.length), trail }
}

function chipOf(raw: string, special?: Unit["special"]): Chip {
  if (special === "keyword") return { raw, kind: "keyword", text: raw, weight: 1, disabled: false }
  if (special === "comment") {
    if (raw.startsWith("/*")) {
      const { body } = commentParts(raw)
      const inner = units(body)
      if (inner.length === 1 && !inner[0]!.special && inner[0]!.from === 0 && inner[0]!.to === body.length) return { ...weighted(body), raw, disabled: true }
      return { raw, kind: "comment", text: body, weight: 1, disabled: true }
    }
    return { raw, kind: "comment", text: raw.replace(/^(#|\/\/)\s*/, ""), weight: 1, disabled: true }
  }
  return { ...weighted(raw), raw, disabled: false }
}

export function parsePrompt(text: string): PromptDoc {
  const found = units(text)
  if (!found.length) return { lead: text, chips: [], seps: [], tail: "" }
  return {
    lead: text.slice(0, found[0]!.from),
    chips: found.map((u) => chipOf(text.slice(u.from, u.to), u.special)),
    seps: found.slice(1).map((u, i) => text.slice(found[i]!.to, u.from)),
    tail: text.slice(found.at(-1)!.to),
  }
}

export function serializePrompt(doc: PromptDoc): string {
  let out = doc.lead
  doc.chips.forEach((c, i) => {
    out += c.raw
    if (i < doc.seps.length) out += doc.seps[i]
  })
  return out + doc.tail
}

export const DEFAULT_SEPARATOR = ", "

export function formatChip(chip: Pick<Chip, "kind" | "text" | "weight" | "network" | "raw" | "disabled">, changes: { text?: string; weight?: number }): string {
  const text = changes.text ?? chip.text
  const weight = changes.weight ?? chip.weight
  if (chip.kind === "network") {
    const match = NETWORK.exec(chip.disabled ? commentParts(chip.raw).body : chip.raw)
    const args = match ? match[2]!.split(":").slice(1) : []
    if (args.length && NUMBER.test(args[0]!)) args[0] = fmt2(weight)
    else args.unshift(fmt2(weight))
    return `<${chip.network ?? "lora"}:${text}:${args.join(":")}>`
  }
  if (chip.kind !== "tag") return text
  const rounded = Math.round(weight * 100) / 100
  return rounded === 1 ? text : `(${text}:${fmt2(rounded)})`
}

function keepDisabled(chip: Chip, raw: string): string {
  if (!chip.disabled || chip.kind === "comment") return raw
  const { lead, trail } = commentParts(chip.raw)
  return `/*${lead}${raw}${trail}*/`
}

function replaceChip(doc: PromptDoc, index: number, raw: string): string {
  const chip = doc.chips[index]
  if (!chip) return serializePrompt(doc)
  const chips = doc.chips.slice()
  chips[index] = { ...chip, raw: keepDisabled(chip, raw) }
  return serializePrompt({ ...doc, chips })
}

export function setChipWeight(doc: PromptDoc, index: number, weight: number): string {
  const chip = doc.chips[index]
  return !chip || (chip.kind !== "tag" && chip.kind !== "network") ? serializePrompt(doc) : replaceChip(doc, index, formatChip(chip, { weight }))
}

export function setChipText(doc: PromptDoc, index: number, text: string): string {
  const chip = doc.chips[index]
  if (!chip) return serializePrompt(doc)
  const trimmed = text.trim()
  if (!trimmed) return removeChip(doc, index)
  return replaceChip(doc, index, chip.kind === "tag" || chip.kind === "network" ? formatChip(chip, { text: trimmed }) : trimmed)
}

export function setChipTexts(doc: PromptDoc, edits: readonly { index: number; text: string }[]): string {
  const chips = doc.chips.slice()
  for (const { index, text } of edits) {
    const chip = doc.chips[index]
    const trimmed = text.trim()
    if (!chip || !trimmed) continue
    chips[index] = { ...chip, raw: keepDisabled(chip, chip.kind === "tag" || chip.kind === "network" ? formatChip(chip, { text: trimmed }) : trimmed) }
  }
  return serializePrompt({ ...doc, chips })
}

export const canToggle = (chip: Chip) => chip.kind !== "keyword" && (chip.disabled || !chip.raw.includes("*/"))

export function toggleChip(doc: PromptDoc, index: number): string {
  const chip = doc.chips[index]
  if (!chip || !canToggle(chip)) return serializePrompt(doc)
  const chips = doc.chips.slice()
  const seps = doc.seps.slice()
  let { lead, tail } = doc
  const last = index === chips.length - 1
  if (chip.disabled) {
    const p = commentParts(chip.raw)
    chips[index] = { ...chip, raw: p.body }
    if (index > 0) seps[index - 1] += p.lead
    else lead += p.lead
    if (!last) seps[index] = p.trail + seps[index]
    else tail = p.trail + tail
  } else if (!last) {
    chips[index] = { ...chip, raw: `/*${chip.raw}${seps[index]}*/` }
    seps[index] = ""
  } else if (index > 0) {
    const before = seps[index - 1]!
    const keep = before.lastIndexOf("\n") + 1
    chips[index] = { ...chip, raw: `/*${before.slice(keep)}${chip.raw}*/` }
    seps[index - 1] = before.slice(0, keep)
  } else {
    chips[index] = { ...chip, raw: `/*${chip.raw}*/` }
  }
  return serializePrompt({ lead, chips, seps, tail })
}

export function removeChip(doc: PromptDoc, index: number): string {
  if (!doc.chips[index]) return serializePrompt(doc)
  const chips = doc.chips.filter((_, i) => i !== index)
  if (!chips.length) return ""
  const seps = doc.seps.slice()
  seps.splice(index < seps.length ? index : Math.max(0, index - 1), 1)
  return serializePrompt({ ...doc, chips, seps })
}

export function moveChip(doc: PromptDoc, from: number, to: number): string {
  if (!doc.chips[from] || from === to) return serializePrompt(doc)
  const chips = doc.chips.slice()
  const [chip] = chips.splice(from, 1)
  chips.splice(Math.max(0, Math.min(to, chips.length)), 0, chip!)
  return serializePrompt({ ...doc, chips })
}

export function appendChips(doc: PromptDoc, text: string, separator = DEFAULT_SEPARATOR): string {
  const added = text.trim()
  if (!added) return serializePrompt(doc)
  const current = serializePrompt(doc)
  if (!doc.chips.length) return `${current.trimEnd()}${current.trim() ? separator : ""}${added}`
  const head = serializePrompt({ ...doc, tail: "" })
  const tailSep = /,\s*$/.test(doc.tail) ? doc.tail.replace(/\s*$/, " ") : separator
  return `${head}${tailSep}${added}`
}

export const displayText = (text: string) => text.replace(/\\(.)/g, "$1")
export const tagKey = (text: string) => displayText(text).trim().toLowerCase().replace(/[\s_]+/g, "_")
export const findTag = (doc: PromptDoc, tag: string) => {
  const key = tagKey(tag)
  return doc.chips.findIndex((c) => c.kind === "tag" && !c.disabled && tagKey(c.text) === key)
}

export function tidyPrompt(text: string): string {
  const doc = parsePrompt(text)
  if (!doc.chips.length) return /^[\s,]*$/.test(text) ? "" : text
  const seps = doc.seps.map((sep) => {
    const breaks = sep.split("\n").length - 1
    const comma = sep.includes(",")
    return breaks > 0 ? `${comma ? "," : ""}${"\n".repeat(Math.min(breaks, 2))}` : comma ? DEFAULT_SEPARATOR : " "
  })
  return serializePrompt({ lead: "", chips: doc.chips, seps, tail: "" })
}

export function toggleTag(text: string, tag: string, separator = DEFAULT_SEPARATOR): string {
  const doc = parsePrompt(text)
  const idx = findTag(doc, tag)
  return idx >= 0 ? removeChip(doc, idx) : appendChips(doc, tag, separator)
}
