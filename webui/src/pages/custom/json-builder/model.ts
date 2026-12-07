/**
 * JSON Builder model, prompt compilers/decompilers (MOSS-Image Layout JSON, FLUX.3,
 * Bria Fibo 2.0 VGL 2.0), box/view geometry, and localized error formatting.
 */
import type { FormTab } from "@/api/types"
import { failureText } from "@/features/errors/error-text"
import { i18n } from "@/i18n"
import { getFormStore } from "@/ui/form-store"

// ── Shared errors, validation & text primitives ──────────────────────────────

export type DraftValue = string | number | { readonly word: string }
export type DraftValues = Readonly<Record<string, DraftValue>>
export const word = (text: string): DraftValue => ({ word: text })

function fill(template: string, values: DraftValues): string {
  return template.replace(/\{\{(\w+)\}\}/g, (m, name: string) => {
    const v = values[name]
    return v === undefined ? m : typeof v === "object" ? v.word : String(v)
  })
}

export class DraftError extends Error {
  override name = "DraftError"
  readonly template: string
  readonly values: DraftValues
  constructor(template: string, values: DraftValues = {}) {
    super(fill(template, values))
    this.template = template
    this.values = values
  }
}

export function check(condition: unknown, template: string, values?: DraftValues): asserts condition {
  if (!condition) throw new DraftError(template, values)
}

export function draftErrorText(error: unknown, language = i18n.language): string {
  if (error instanceof DraftError) {
    const replace = Object.fromEntries(Object.entries(error.values).map(([k, v]) => [k, typeof v === "object" ? i18n.t(v.word, { lng: language }) : v]))
    return i18n.t(error.template, { lng: language, replace, defaultValue: error.template })
  }
  if (error instanceof SyntaxError) return i18n.t("The text is not valid JSON.", { lng: language })
  return failureText(error, {}, language)
}

type Json = Record<string, unknown>
type JsonValue = null | boolean | number | string | JsonValue[] | { [key: string]: JsonValue }

export const isObject = (value: unknown): value is Json => value !== null && typeof value === "object" && !Array.isArray(value)
const has = (value: Json, key: string) => Object.prototype.hasOwnProperty.call(value, key)
export const isFiniteBox = (box: unknown): box is Box => Array.isArray(box) && box.length === 4 && box.every((v) => typeof v === "number" && Number.isFinite(v))
const flat = (s: string) => s.replace(/\s+/g, " ").trim()
export const metaTags = (meta: string): string[] => meta.split(",").map(flat).filter(Boolean)
const withExtra = (prompt: string, extra: string) => {
  const tail = flat(extra)
  return tail ? `${prompt}\n${tail}` : prompt
}
const QUOTED_TEXT = /^Text reading "((?:[^"\\]|\\.)*)",\s*/
const pyRound9 = (v: number) => {
  const r = Number(v.toFixed(9))
  return Object.is(r, -0) ? 0 : r
}

function fields(value: unknown, allowed: ReadonlySet<string>, required: ReadonlySet<string>, location: DraftValue): asserts value is Json {
  check(isObject(value), "{{location}} must be an object", { location })
  const unknown = Object.keys(value).filter((k) => !allowed.has(k))
  const missing = [...required].filter((k) => !has(value, k))
  check(unknown.length === 0, "{{location}}: unknown fields {{fields}}", { location, fields: JSON.stringify(unknown.sort()) })
  check(missing.length === 0, "{{location}}: missing fields {{fields}}", { location, fields: JSON.stringify(missing.sort()) })
}

function nonemptyText(value: unknown, location: string): asserts value is string {
  check(typeof value === "string" && value.trim().length > 0, "{{location}} must be nonempty text", { location })
}

function nonemptyStrings(value: unknown, location: string): void {
  check(Array.isArray(value), "{{location}} must be an array", { location })
  value.forEach((item, i) => nonemptyText(item, `${location}[${i}]`))
}

function checkFiniteNumbers(box: unknown[], location: string): asserts box is Box {
  check(box.every((v) => typeof v === "number" && Number.isFinite(v)), "{{location}} must contain four finite numbers", { location })
}

// ── Shared types & constants ─────────────────────────────────────────────────

export const LABELS = ["object", "character", "text"] as const
export const CANVAS_TYPES = ["single", "multi_panel", "collage"] as const
export const PROMPT_FORMATS = ["moss", "flux3", "vgl"] as const
export const PROMPT_FORMAT_NAMES: Record<PromptFormat, string> = { moss: "MOSS-Image", flux3: "FLUX.3", vgl: "Fibo VGL" }
export const LABEL_NAMES = { object: "Object", character: "Character", text: "Text" } as const
export const ASPECT_RATIOS = ["1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9"] as const

export type Label = (typeof LABELS)[number]
export type CanvasType = (typeof CANVAS_TYPES)[number]
export type PromptFormat = (typeof PROMPT_FORMATS)[number]
export type AspectRatio = (typeof ASPECT_RATIOS)[number]
export type Box = [x1: number, y1: number, x2: number, y2: number]
export type Item = { id: number; label: Label; caption: string; text: string; bbox: Box }
export type LayoutDraft = {
  width: number
  height: number
  summary: { caption: string; meta: string[]; canvas: CanvasType }
  items: { label: Label; caption: string; bbox: Box; text?: string }[]
}
export type BuilderDraft = {
  width: number
  height: number
  caption: string
  meta: string
  extra: string
  canvas: CanvasType
  items: Item[]
  format?: PromptFormat
  vgl?: Partial<VglFields>
}
export type EditableField = { kind: "summary" } | { kind: "item"; id: number; field: "caption" | "text" }
export type Missing = "caption" | `item:${number}:caption` | `item:${number}:text`

// ── MOSS-Image compiler & decompiler ─────────────────────────────────────────

export const escapeParens = (prompt: string) => prompt.replace(/\\*\(/g, "\\(").replace(/\\*\)/g, "\\)")
export const unescapeParens = (text: string) => text.replace(/\\+([()])/g, "$1")
export const restoreJsonParens = (prompt: string) => prompt.replace(/(?<!\\)((?:\\\\)*)\\([()])/g, (_m, runs: string, p: string) => `${runs}\\\\${p}`)

/** `JSON.parse` that refuses duplicate keys and overflowing numbers. */
export function parseUniqueJson(source: string): JsonValue {
  let parsed: JsonValue
  try {
    parsed = JSON.parse(source) as JsonValue
  } catch {
    throw new DraftError("Invalid JSON")
  }
  const stack: (Set<string> | null)[] = []
  let expectKey = false
  for (const [tok] of source.matchAll(/"(?:\\.|[^"\\])*"|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?|[{}[\]:,]/g)) {
    if (tok === "{") {
      stack.push(new Set())
      expectKey = true
    } else if (tok === "[") {
      stack.push(null)
      expectKey = false
    } else if (tok === "}" || tok === "]") {
      stack.pop()
      expectKey = false
    } else if (tok === ":") {
      expectKey = false
    } else if (tok === ",") {
      expectKey = stack[stack.length - 1] !== null
    } else if (tok[0] === '"') {
      if (expectKey) {
        const name = JSON.parse(tok) as string
        const keys = stack[stack.length - 1]!
        check(!keys.has(name), "Duplicate JSON key: {{name}}", { name })
        keys.add(name)
        expectKey = false
      }
    } else if (!Number.isFinite(Number(tok))) {
      throw new DraftError("Invalid JSON number: {{token}}", { token: tok })
    }
  }
  return parsed
}

const ROOT_FIELDS = new Set(["width", "height", "bbox_coord_space", "bbox_format", "summary", "items"])
const SUMMARY_FIELDS = new Set(["caption", "meta", "canvas", "palette"])
const ITEM_FIELDS = new Set(["label", "caption", "bbox", "text", "tags", "palette"])
const ITEM_REQUIRED = new Set(["label", "caption", "bbox"])

function centeredBox(box: unknown, width: number, height: number, location: string): number[] {
  check(Array.isArray(box) && box.length === 4, "{{location}} must be [x1,y1,x2,y2]", { location })
  checkFiniteNumbers(box, location)
  const [x1, y1, x2, y2] = box
  check(x1 < x2 && y1 < y2, "{{location}} must have positive width and height", { location })
  check(0 <= x1 && x2 <= width && 0 <= y1 && y2 <= height, "{{location}} exceeds the {{width}}x{{height}} canvas", { location, width, height })
  const hw = Math.floor(width / 2)
  const hh = Math.floor(height / 2)
  const out = [Math.floor(pyRound9(y1)) - hh, Math.floor(pyRound9(x1)) - hw, Math.ceil(pyRound9(y2)) - hh, Math.ceil(pyRound9(x2)) - hw] as const
  check(out[0] < out[2] && out[1] < out[3], "{{location}} is too small at export precision", { location })
  return [...out]
}

export function compilePrompt(input: unknown): string {
  const draft = typeof input === "string" ? parseUniqueJson(input) : input
  check(isObject(draft), "Draft must be a JSON object")
  if (has(draft, "caption")) {
    fields(draft, new Set(["caption"]), new Set(["caption"]), word("Caption draft"))
    nonemptyText(draft.caption, "caption")
    return escapeParens(draft.caption)
  }
  fields(draft, ROOT_FIELDS, ROOT_FIELDS, word("Layout draft"))
  for (const field of ["width", "height"] as const) {
    const v = draft[field]
    check(Number.isInteger(v) && (v as number) > 0 && (v as number) % 16 === 0, "{{field}} must be a positive integer multiple of 16", { field })
  }
  const w = draft.width as number
  const h = draft.height as number
  check(draft.bbox_coord_space === "abs", "Draft bbox_coord_space must be abs")
  check(draft.bbox_format === "xyxy", "Draft bbox_format must be xyxy")

  const summary = draft.summary
  fields(summary, SUMMARY_FIELDS, new Set(["caption"]), "summary")
  nonemptyText(summary.caption, "summary.caption")
  if ("canvas" in summary) check((CANVAS_TYPES as readonly unknown[]).includes(summary.canvas), "summary.canvas must be single, multi_panel or collage")
  for (const k of ["meta", "palette"]) if (k in summary) nonemptyStrings(summary[k], `summary.${k}`)

  const items = draft.items
  check(Array.isArray(items) && items.length > 0, "items must be a nonempty flat array")
  const compiledItems = items.map((item, i) => {
    const loc = `items[${i}]`
    fields(item, ITEM_FIELDS, ITEM_REQUIRED, loc)
    check((LABELS as readonly unknown[]).includes(item.label), "{{location}} must be object, character or text", { location: `${loc}.label` })
    nonemptyText(item.caption, `${loc}.caption`)
    if (item.label === "text") check("text" in item, "{{location}}: text items require literal text", { location: loc })
    if ("text" in item) nonemptyText(item.text, `${loc}.text`)
    for (const k of ["tags", "palette"]) if (k in item) nonemptyStrings(item[k], `${loc}.${k}`)
    return Object.fromEntries(Object.entries(item).map(([k, v]) => [k, k === "bbox" ? centeredBox(v, w, h, `${loc}.bbox`) : v]))
  })
  return escapeParens(JSON.stringify({ summary, items: compiledItems, bbox_coord_space: "abs_centralized", bbox_format: "yxyx" }))
}

export function splitPrompt(prompt: string): { json: string; extra: string } {
  const s = prompt.trim()
  if (!s.startsWith("{")) return { json: s, extra: "" }
  let depth = 0
  let inStr = false
  for (let i = 0; i < s.length; i++) {
    const c = s[i]
    if (inStr) {
      if (c === "\\") i++
      else if (c === '"') inStr = false
    } else if (c === '"') inStr = true
    else if (c === "{") depth++
    else if (c === "}" && --depth === 0) return { json: s.slice(0, i + 1), extra: s.slice(i + 1).trim() }
  }
  return { json: s, extra: "" }
}

function normalizeDraft(value: unknown): LayoutDraft {
  check(isObject(value), "Draft must be an object")
  for (const field of ["width", "height"] as const) {
    const d = value[field]
    check(typeof d === "number" && Number.isFinite(d) && d > 0, "{{field}} must be a positive number", { field })
  }
  const summary = value.summary
  check(isObject(summary), "{{location}} must be an object", { location: "summary" })
  nonemptyText(summary.caption, "summary.caption")
  const canvas = summary.canvas === undefined ? "single" : summary.canvas
  check((CANVAS_TYPES as readonly unknown[]).includes(canvas), "summary.canvas must be single, multi_panel or collage")
  const meta: string[] = []
  if (summary.meta !== undefined) {
    nonemptyStrings(summary.meta, "summary.meta")
    meta.push(...(summary.meta as string[]))
  }
  const items = value.items
  check(Array.isArray(items) && items.length > 0, "items must be a nonempty array")
  const cleanItems = items.map((item, i) => {
    const loc = `items[${i}]`
    check(isObject(item), "{{location}} must be an object", { location: loc })
    check((LABELS as readonly unknown[]).includes(item.label), "{{location}} must be object, character or text", { location: `${loc}.label` })
    nonemptyText(item.caption, `${loc}.caption`)
    const box = item.bbox
    check(Array.isArray(box) && box.length === 4, "{{location}} must be [x1,y1,x2,y2]", { location: `${loc}.bbox` })
    checkFiniteNumbers(box, `${loc}.bbox`)
    check(box[0] < box[2] && box[1] < box[3], "{{location}} must have positive width and height", { location: `${loc}.bbox` })
    const clean: LayoutDraft["items"][number] = { label: item.label as Label, caption: item.caption, bbox: [...box] as Box }
    if (item.label === "text") {
      nonemptyText(item.text, `${loc}.text`)
      clean.text = item.text
    }
    return clean
  })
  return { width: value.width as number, height: value.height as number, summary: { caption: summary.caption, meta, canvas: canvas as CanvasType }, items: cleanItems }
}

export function decompilePrompt(input: unknown, width: number, height: number): LayoutDraft {
  const draft = typeof input === "string" ? (JSON.parse(restoreJsonParens(input)) as unknown) : input
  check(isObject(draft), "Prompt must be a JSON object")
  if (typeof draft.width === "number" && typeof draft.height === "number") return normalizeDraft(draft)
  check(Number.isFinite(width) && width > 0, "A valid width is required to decompile a prompt")
  check(Number.isFinite(height) && height > 0, "A valid height is required to decompile a prompt")
  check(draft.bbox_coord_space === "abs_centralized", "Prompt bbox_coord_space must be abs_centralized")
  check(draft.bbox_format === "yxyx", "Prompt bbox_format must be yxyx")
  check(Array.isArray(draft.items), "Prompt items must be an array")
  const hw = Math.floor(width / 2)
  const hh = Math.floor(height / 2)
  const items = draft.items.map((item, i) => {
    check(isObject(item), "{{location}} must be an object", { location: `items[${i}]` })
    const box = item.bbox
    check(Array.isArray(box) && box.length === 4, "{{location}} must be [y1,x1,y2,x2]", { location: `items[${i}].bbox` })
    checkFiniteNumbers(box, `items[${i}].bbox`)
    const [y1, x1, y2, x2] = box
    return { ...item, bbox: [x1 + hw, y1 + hh, x2 + hw, y2 + hh] }
  })
  return normalizeDraft({ width, height, bbox_coord_space: "abs", bbox_format: "xyxy", summary: draft.summary, items })
}

// ── FLUX.3 layout compiler & decompiler ──────────────────────────────────────

export const CANVAS = 1000
export type Flux3Row = { id: string; bbox: Box; desc: string }
type PromptStateLike = Pick<BuilderDraft, "width" | "height" | "caption" | "meta" | "extra"> & {
  items: { label: Label; caption: string; text: string; bbox: Box }[]
  vgl?: Partial<VglFields>
}

const clampGrid = (v: number) => Math.min(CANVAS, Math.max(0, v))
const ID_NOUNS: Record<Label, string> = { object: "object", character: "person", text: "En_Text" }

export function canvasBox(bbox: Box, width: number, height: number): Box {
  check(width > 0 && height > 0, "The canvas needs a positive size")
  const [x1, y1, x2, y2] = bbox
  check(x1 < x2 && y1 < y2, "A box must have a positive width and height")
  const box: Box = [clampGrid(Math.floor((y1 / height) * CANVAS)), clampGrid(Math.floor((x1 / width) * CANVAS)), clampGrid(Math.ceil((y2 / height) * CANVAS)), clampGrid(Math.ceil((x2 / width) * CANVAS))]
  check(box[0] < box[2] && box[1] < box[3], "A box is too small for the 0-1000 canvas")
  return box
}

export function flux3Rows(state: PromptStateLike): Flux3Row[] {
  const order = state.items.map((item, index) => ({ item, index })).sort((a, b) => a.item.bbox[0] - b.item.bbox[0] || a.item.bbox[1] - b.item.bbox[1] || a.index - b.index)
  const counts: Partial<Record<Label, number>> = {}
  const rows: Flux3Row[] = new Array(state.items.length)
  for (const { item, index } of order) {
    const caption = flat(item.caption)
    check(caption.length > 0, "Item {{n}} needs a caption", { n: index + 1 })
    const n = (counts[item.label] = (counts[item.label] ?? 0) + 1)
    let desc = caption
    if (item.label === "text") {
      const wording = item.text.replace(/\r?\n/g, "\\n").trim()
      check(wording.length > 0, "Item {{n}} needs the text to render", { n: index + 1 })
      desc = `Text reading "${wording}", ${caption}`
    }
    rows[index] = { id: `${ID_NOUNS[item.label]}_${n}`, bbox: canvasBox(item.bbox, state.width, state.height), desc }
  }
  return rows
}

export function citedCaption(caption: string, meta: string, rows: Flux3Row[]): string {
  let out = flat(caption)
  check(out.length > 0, "The summary caption must be nonempty text")
  const tags = metaTags(meta)
  if (tags.length) out = `${out.replace(/[.\s]*$/, ".")} Style: ${tags.join(", ")}.`
  const missing = rows.filter((r) => !out.includes(`<${r.id}>`))
  if (missing.length) {
    const idOf = (r: Flux3Row) => {
      const w = (r.desc.split(/[,.;:]/)[0] ?? r.desc).trim().split(/\s+/).slice(0, 8).join(" ")
      return w.charAt(0).toLowerCase() + w.slice(1)
    }
    out = `${out.replace(/[.\s]*$/, ".")} Elements: ${missing.map((r) => `${idOf(r)} <${r.id}>`).join(", ")}.`
  }
  return out
}

export function finalFlux3Prompt(state: PromptStateLike): string {
  check(state.items.length > 0, "Add at least one item")
  const rows = flux3Rows(state)
  return withExtra(`${citedCaption(state.caption, state.meta, rows)} ${JSON.stringify(rows)}`, state.extra)
}

export function splitFlux3Prompt(text: string): { caption: string; rows: unknown[] | null; extra: string } {
  const lines = text.trim().split(/\r?\n/)
  for (let cut = lines.length; cut > 0; cut--) {
    const body = lines.slice(0, cut).join(" ").trimEnd()
    const extra = lines.slice(cut).join(" ").trim()
    for (let i = body.length - 1; i >= 0; i--) {
      if (body[i] !== "[") continue
      try {
        const rows: unknown = JSON.parse(body.slice(i))
        if (Array.isArray(rows)) return { caption: body.slice(0, i).trimEnd(), rows, extra }
      } catch {
        // not the table opening bracket
      }
    }
  }
  return { caption: text.trim(), rows: null, extra: "" }
}

const isBoxRow = (row: unknown): row is Flux3Row => isObject(row) && typeof row.id === "string" && typeof row.desc === "string" && isFiniteBox(row.bbox)

export function isFlux3Prompt(text: string): boolean {
  const { rows } = splitFlux3Prompt(text)
  return rows !== null && rows.length > 0 && rows.every(isBoxRow)
}

export function decompileFlux3Prompt(text: string, width: number, height: number): { draft: LayoutDraft; extra: string } {
  check(Number.isFinite(width) && width > 0 && Number.isFinite(height) && height > 0, "width and height must be positive numbers")
  const { caption, rows, extra } = splitFlux3Prompt(text)
  if (!rows?.length) throw new DraftError("Not a FLUX.3 layout prompt: no element table at the end")
  const items = rows.map((row, i) => {
    check(isBoxRow(row), "Row {{n}} must have an id, a bbox and a desc", { n: i + 1 })
    const [y1, x1, y2, x2] = row.bbox.map(clampGrid) as Box
    check(y1 < y2 && x1 < x2, "Row {{n}}: the box must have a positive size", { n: i + 1 })
    const bbox: Box = [Math.round((x1 / CANVAS) * width), Math.round((y1 / CANVAS) * height), Math.round((x2 / CANVAS) * width), Math.round((y2 / CANVAS) * height)]
    const quoted = QUOTED_TEXT.exec(row.desc)
    if (/(^|_)Text_\d+$/.test(row.id) || quoted) {
      const wording = quoted ? (quoted[1] ?? "").replace(/\\n/g, "\n") : (/"((?:[^"\\]|\\.)*)"/.exec(row.desc)?.[1] ?? "")
      return { label: "text" as const, caption: quoted ? row.desc.slice(quoted[0].length) || row.desc : row.desc, text: wording, bbox }
    }
    return { label: (/^(person|man|woman|girl|boy|character|child)_\d+$/i.test(row.id) ? "character" : "object") as Label, caption: row.desc, bbox }
  })
  let summary = caption.replace(/\s*Elements: [^]*$/, "").replace(/\s*<[A-Za-z][A-Za-z0-9_]*>/g, "").trim()
  let meta: string[] = []
  const style = /\s*Style: ([^.]*)\.\s*$/.exec(summary)
  if (style) {
    meta = metaTags(style[1] ?? "")
    summary = summary.slice(0, style.index).trim()
  }
  check(summary.length > 0, "The caption before the element table is empty")
  return { draft: { width, height, summary: { caption: summary, meta, canvas: "single" }, items }, extra }
}

// ── Bria Fibo 2.0 VGL 2.0 compiler & decompiler ──────────────────────────────

export const VGL_LICENSE = "CC BY-NC 4.0"
export const VGL_STYLE_MEDIUMS = ["photograph", "digital illustration", "3D render", "anime illustration", "oil painting"] as const

export type VglFields = {
  styleMedium: string
  backgroundSetting: string
  lightingConditions: string
  lightingDirection: string
  lightingShadows: string
  composition: string
  colorScheme: string
  moodAtmosphere: string
  depthOfField: string
  focus: string
  cameraAngle: string
  lensFocalLength: string
}

export const DEFAULT_VGL: VglFields = {
  styleMedium: "photograph",
  backgroundSetting: "studio environment with clean backdrop",
  lightingConditions: "soft balanced studio lighting",
  lightingDirection: "front-left key light",
  lightingShadows: "soft diffused shadows",
  composition: "balanced rule of thirds",
  colorScheme: "natural harmonious palette",
  moodAtmosphere: "calm and focused",
  depthOfField: "moderate depth of field",
  focus: "sharp focus on primary subject",
  cameraAngle: "eye-level",
  lensFocalLength: "50mm standard",
}

export type VglObject = { description: string; location?: string; relationship?: string; relative_size?: string; shape_and_color?: string }
export type VglDocument = {
  short_description: string
  objects: VglObject[]
  background_setting: string
  lighting: { conditions: string; direction: string; shadows: string }
  aesthetics: { composition: string; color_scheme: string; mood_atmosphere: string }
  photographic_characteristics: { depth_of_field: string; focus: string; camera_angle: string; lens_focal_length: string }
  style_medium: string
  artistic_style?: string
  text_render?: { text: string; description: string; location: string }[]
}

const VGL_SPEC: readonly [keyof VglFields, "root" | "lighting" | "aesthetics" | "photographic_characteristics", string][] = [
  ["styleMedium", "root", "style_medium"],
  ["backgroundSetting", "root", "background_setting"],
  ["lightingConditions", "lighting", "conditions"],
  ["lightingDirection", "lighting", "direction"],
  ["lightingShadows", "lighting", "shadows"],
  ["composition", "aesthetics", "composition"],
  ["colorScheme", "aesthetics", "color_scheme"],
  ["moodAtmosphere", "aesthetics", "mood_atmosphere"],
  ["depthOfField", "photographic_characteristics", "depth_of_field"],
  ["focus", "photographic_characteristics", "focus"],
  ["cameraAngle", "photographic_characteristics", "camera_angle"],
  ["lensFocalLength", "photographic_characteristics", "lens_focal_length"],
]

export function describeBoxLocation(bbox: Box, width: number, height: number): string {
  const cx = (bbox[0] + bbox[2]) / 2 / Math.max(width, 1)
  const cy = (bbox[1] + bbox[3]) / 2 / Math.max(height, 1)
  const v = cy < 0.34 ? "top" : cy > 0.66 ? "bottom" : "middle"
  const h = cx < 0.34 ? "left" : cx > 0.66 ? "right" : "center"
  return v === "middle" ? (h === "center" ? "center" : `center-${h}`) : h === "center" ? `${v}-center` : `${v}-${h}`
}

export function describeRelativeSize(bbox: Box, width: number, height: number): string {
  const ratio = (Math.max(0, bbox[2] - bbox[0]) * Math.max(0, bbox[3] - bbox[1])) / Math.max(width * height, 1)
  return ratio < 0.08 ? "small" : ratio < 0.25 ? "medium" : ratio < 0.55 ? "large" : "dominant"
}

function boxFromLocation(location: string | undefined, size: string | undefined, width: number, height: number, index: number): Box {
  const loc = (location ?? "").toLowerCase()
  const sz = (size ?? "medium").toLowerCase()
  const frac = sz.includes("small") ? 0.24 : sz.includes("dominant") ? 0.68 : sz.includes("large") ? 0.48 : 0.34
  const bw = Math.max(16, Math.round(width * frac))
  const bh = Math.max(16, Math.round(height * frac))
  let cx = loc.includes("left") ? 0.26 : loc.includes("right") ? 0.74 : 0.5
  let cy = loc.includes("top") || loc.includes("upper") ? 0.26 : loc.includes("bottom") || loc.includes("lower") ? 0.74 : 0.5
  if (!loc) {
    cx = Math.min(0.8, 0.28 + (index % 3) * 0.22)
    cy = Math.min(0.8, 0.32 + Math.floor(index / 3) * 0.24)
  }
  const x1 = clamp(Math.round(cx * width - bw / 2), 0, width - bw)
  const y1 = clamp(Math.round(cy * height - bh / 2), 0, height - bh)
  return [x1, y1, x1 + bw, y1 + bh]
}

export function buildVglDocument(state: PromptStateLike): VglDocument {
  const short_description = flat(state.caption)
  check(short_description.length > 0, "The summary caption must be nonempty text")
  check(state.items.length > 0, "Add at least one item")
  const vgl: VglFields = { ...DEFAULT_VGL, ...state.vgl }
  const objects: VglObject[] = []
  const textRender: NonNullable<VglDocument["text_render"]> = []
  state.items.forEach((item, i) => {
    const desc = flat(item.caption)
    check(desc.length > 0, "Item {{n}} needs a caption", { n: i + 1 })
    const location = describeBoxLocation(item.bbox, state.width, state.height)
    const relative_size = describeRelativeSize(item.bbox, state.width, state.height)
    if (item.label === "text") {
      const wording = item.text.trim()
      check(wording.length > 0, "Item {{n}} needs the text to render", { n: i + 1 })
      textRender.push({ text: wording, description: desc, location })
      objects.push({ description: `Text reading "${wording}", ${desc}`, location, relationship: i === 0 ? "primary subject" : "scene element", relative_size })
    } else {
      objects.push({ description: desc, location, relationship: item.label === "character" ? "primary character" : i === 0 ? "primary subject" : "supporting object", relative_size })
    }
  })
  const groups = { root: {} as Json, lighting: {} as Json, aesthetics: {} as Json, photographic_characteristics: {} as Json }
  for (const [field, group, key] of VGL_SPEC) groups[group][key] = flat(vgl[field]) || DEFAULT_VGL[field]
  const meta = metaTags(state.meta)
  const doc = {
    short_description,
    objects,
    ...groups.root,
    lighting: groups.lighting,
    aesthetics: groups.aesthetics,
    photographic_characteristics: groups.photographic_characteristics,
  } as VglDocument
  if (meta.length) doc.artistic_style = meta.join(", ")
  if (textRender.length) doc.text_render = textRender
  return doc
}

export const finalVglPrompt = (state: PromptStateLike) => withExtra(JSON.stringify(buildVglDocument(state)), state.extra)

function splitVglJson(text: string): { doc: Json | null; extra: string } {
  const s = text.trim()
  if (!s.startsWith("{")) return { doc: null, extra: "" }
  const { json, extra } = splitPrompt(s)
  try {
    const parsed: unknown = JSON.parse(json)
    if (isObject(parsed)) return { doc: parsed, extra: extra.replace(/\r?\n+/g, " ").trim() }
  } catch {
    // not valid JSON
  }
  return { doc: null, extra: "" }
}

export function isVglPrompt(text: string): boolean {
  const { doc } = splitVglJson(text)
  return Boolean(doc && typeof doc.short_description === "string" && Array.isArray(doc.objects) && ("style_medium" in doc || "lighting" in doc || "aesthetics" in doc))
}

export function decompileVglPrompt(text: string, width: number, height: number): { draft: LayoutDraft; vgl: Partial<VglFields>; extra: string } {
  check(Number.isFinite(width) && width > 0 && Number.isFinite(height) && height > 0, "width and height must be positive numbers")
  const { doc, extra } = splitVglJson(text)
  if (!doc || typeof doc.short_description !== "string" || !Array.isArray(doc.objects)) throw new DraftError("Not a valid Bria Fibo 2.0 VGL JSON prompt")
  const caption = flat(doc.short_description)
  check(caption.length > 0, "VGL short_description must be nonempty text")
  const objects = doc.objects.filter(isObject)
  check(objects.length > 0, "VGL objects array must contain at least one item")
  const items = objects.map((obj, i) => {
    const rawDesc = typeof obj.description === "string" ? flat(obj.description) : ""
    check(rawDesc.length > 0, "Object {{n}} needs a description", { n: i + 1 })
    const bbox = boxFromLocation(typeof obj.location === "string" ? obj.location : undefined, typeof obj.relative_size === "string" ? obj.relative_size : undefined, width, height, i)
    const quoted = QUOTED_TEXT.exec(rawDesc)
    if (quoted) return { label: "text" as const, text: (quoted[1] ?? "").replace(/\\n/g, "\n"), caption: rawDesc.slice(quoted[0].length) || rawDesc, bbox }
    const rel = typeof obj.relationship === "string" ? obj.relationship.toLowerCase() : ""
    return { label: (rel.includes("character") || rel.includes("person") ? "character" : "object") as Label, caption: rawDesc, bbox }
  })
  const vgl: Partial<VglFields> = {}
  for (const [field, group, key] of VGL_SPEC) {
    const bag = group === "root" ? doc : isObject(doc[group]) ? (doc[group] as Json) : null
    const val = bag?.[key]
    if (typeof val === "string" && val.trim()) vgl[field] = val.trim()
  }
  const meta = typeof doc.artistic_style === "string" ? metaTags(doc.artistic_style) : []
  return { draft: { width, height, summary: { caption, meta, canvas: "single" }, items }, vgl, extra }
}

// ── Draft manipulation, canvas geometry & form size limit ────────────────────

export const MP_PIXELS = 1024 * 1024
export const MIN_BOX = 16
export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
export const round16 = (v: number) => Math.max(16, Math.round(v / 16) * 16)

export function defaultBbox(width: number, height: number, index = 0): Box {
  const side = Math.min(width, height)
  const s = Math.min(side, Math.max(MIN_BOX, Math.round(side * 0.3)))
  const m = Math.min(Math.round(side * 0.1), side - s)
  const offset = Math.min(index * Math.max(16, Math.round(side * 0.05)), width - m - s, height - m - s)
  return [m + offset, m + offset, m + s + offset, m + s + offset]
}

export const newItem = (id: number, width: number, height: number, index = 0): Item => ({
  id,
  label: "object" as const,
  caption: "",
  text: "",
  bbox: defaultBbox(width, height, index),
})

export function rescaleBox(bbox: Box, oldW: number, oldH: number, width: number, height: number): Box {
  const x1 = clamp(Math.round((bbox[0] * width) / oldW), 0, width - MIN_BOX)
  const y1 = clamp(Math.round((bbox[1] * height) / oldH), 0, height - MIN_BOX)
  return [x1, y1, clamp(Math.round((bbox[2] * width) / oldW), x1 + MIN_BOX, width), clamp(Math.round((bbox[3] * height) / oldH), y1 + MIN_BOX, height)]
}

export function resolutionFor(mp: number, ar: string): { width: number; height: number } | null {
  const [aw, ah] = ar.split(":").map(Number)
  if (!(mp > 0) || !aw || !ah) return null
  const area = mp * MP_PIXELS
  const w = Math.sqrt((area * aw) / ah)
  return { width: round16(w), height: round16(area / w) }
}

export function moveBox(bbox: Box, dx: number, dy: number, width: number, height: number): Box {
  const w = bbox[2] - bbox[0]
  const h = bbox[3] - bbox[1]
  const x1 = clamp(Math.round(bbox[0] + dx), 0, width - w)
  const y1 = clamp(Math.round(bbox[1] + dy), 0, height - h)
  return [x1, y1, x1 + w, y1 + h]
}

export function resizeBox(bbox: Box, dx: number, dy: number, width: number, height: number): Box {
  return [bbox[0], bbox[1], clamp(Math.round(bbox[2] + dx), bbox[0] + MIN_BOX, width), clamp(Math.round(bbox[3] + dy), bbox[1] + MIN_BOX, height)]
}

export function buildDraft(state: BuilderDraft) {
  const meta = metaTags(state.meta)
  const { canvas, caption } = state
  const summary: { meta?: string[]; canvas: CanvasType; caption: string } = meta.length ? { meta, canvas, caption } : { canvas, caption }
  return {
    width: state.width,
    height: state.height,
    bbox_coord_space: "abs" as const,
    bbox_format: "xyxy" as const,
    summary,
    items: state.items.map((item) => {
      const out: { label: Label; caption: string; bbox: number[]; text?: string } = { label: item.label, caption: item.caption, bbox: item.bbox.map(Math.round) }
      if (item.label === "text") out.text = item.text
      return out
    }),
  }
}

export const missingMessageId = (missing: Missing) => `json-builder-missing-${missing.replace(/:/g, "-")}`

export function missingFields(state: BuilderDraft): Set<Missing> {
  const missing = new Set<Missing>()
  if (!state.caption.trim()) missing.add("caption")
  for (const item of state.items) {
    if (!item.caption.trim()) missing.add(`item:${item.id}:caption`)
    if (item.label === "text" && !item.text.trim()) missing.add(`item:${item.id}:text`)
  }
  return missing
}

export function finalPrompt(state: BuilderDraft): string {
  if (state.format === "flux3") return finalFlux3Prompt(state)
  if (state.format === "vgl") return finalVglPrompt(state)
  const flatten = (s: string) => s.replace(/[\r\n]/g, " ")
  const prompt = compilePrompt(
    JSON.stringify(
      buildDraft({
        ...state,
        caption: flatten(state.caption),
        meta: flatten(state.meta),
        items: state.items.map((it) => ({ ...it, caption: flatten(it.caption), text: flatten(it.text) })),
      }),
    ),
  )
  return withExtra(prompt, state.extra)
}

export function fromDraft(draft: LayoutDraft, lastId: number): Omit<BuilderDraft, "format" | "vgl"> & { lastId: number } {
  let id = lastId
  return {
    width: draft.width,
    height: draft.height,
    caption: unescapeParens(draft.summary.caption),
    meta: draft.summary.meta.map(unescapeParens).join(", "),
    extra: "",
    canvas: draft.summary.canvas,
    items: draft.items.map((it) => ({ id: ++id, label: it.label, caption: unescapeParens(it.caption), text: unescapeParens(it.text ?? ""), bbox: [...it.bbox] as Box })),
    lastId: id,
  }
}

export function sizeLimit(tab: FormTab, width: number, height: number): number | null {
  const core = getFormStore(tab).getState().index.inputs.get("core")
  const maxOf = (name: string) => {
    const node = core?.get(name)
    return node && (node.type === "slider" || node.type === "number") && typeof node.maximum === "number" ? node.maximum : Number.POSITIVE_INFINITY
  }
  const exceeded = [maxOf("width"), maxOf("height")].filter((max, i) => [width, height][i]! > max)
  return exceeded.length ? Math.min(...exceeded) : null
}

// ── Canvas view math ─────────────────────────────────────────────────────────

export type View = { scale: number; panX: number; panY: number }
export const MIN_ZOOM = 0.25
export const MAX_ZOOM = 8
export const ZOOM_STEP = 1.2
export const RESET_VIEW: View = { scale: 1, panX: 0, panY: 0 }
export const itemColor = (index: number) => `var(--chart-${(index % 5) + 1})`

export function fitStage(width: number, height: number, ratio: number): { width: number; height: number } {
  const cw = Math.max(1, width)
  const ch = Math.max(1, height)
  return cw / ratio > ch ? { width: ch * ratio, height: ch } : { width: cw, height: cw / ratio }
}

export const clampAxis = (pan: number, areaSize: number, stageSize: number) => clamp(pan, -Math.abs(stageSize - areaSize) / 2, Math.abs(stageSize - areaSize) / 2) + 0

export const clampView = (view: View, area: { width: number; height: number }, stage: { width: number; height: number }): View => ({
  ...view,
  panX: clampAxis(view.panX, area.width, stage.width * view.scale),
  panY: clampAxis(view.panY, area.height, stage.height * view.scale),
})

export function zoomAbout(view: View, x: number, y: number, factor: number): View {
  const scale = clamp(view.scale * factor, MIN_ZOOM, MAX_ZOOM)
  const ratio = scale / view.scale
  return ratio === 1 ? view : { scale, panX: view.panX + (x - view.panX) * (1 - ratio), panY: view.panY + (y - view.panY) * (1 - ratio) }
}
