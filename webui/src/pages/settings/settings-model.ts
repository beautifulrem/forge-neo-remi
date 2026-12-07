/** Settings schema indexing, bilingual search, mode filtering, virtualized row flattening, import/export, and localization template builder. */
import { api } from "@/api/endpoints"
import { DEFAULT_LOCALE, i18n } from "@/i18n"
import { downloadJson } from "@/lib/download"
import { jsonEqual } from "@/ui/conditions"
import type { HtmlNode, Json, MarkdownNode, Node, RowNode, SeparatorNode, SettingNode, SettingsSchema } from "@/ui/schema"
import { isInput } from "@/ui/schema"

export type SettingItem =
  | { kind: "setting"; key: string; node: SettingNode }
  | { kind: "row"; keys: string[]; node: RowNode; nodes: SettingNode[] }
  | { kind: "markdown"; node: MarkdownNode }
  | { kind: "html"; node: HtmlNode }
  | { kind: "separator"; node: SeparatorNode }

export type SettingsSection = { id: string; label: string; categoryId: string; categoryLabel: string; items: SettingItem[] }
export type SettingsCategory = { id: string; label: string; sections: SettingsSection[] }
export type SettingsIndex = { categories: SettingsCategory[]; sections: SettingsSection[]; byKey: Map<string, { node: SettingNode; section: SettingsSection }> }

const shown = (node: Node): node is SettingNode => isInput(node) && node.type !== "state" && !node.hidden

export function buildSettingsIndex(schema: SettingsSchema): SettingsIndex {
  const categories: SettingsCategory[] = []
  const sections: SettingsSection[] = []
  const byKey = new Map<string, { node: SettingNode; section: SettingsSection }>()
  const seen = new Set<string>()
  for (const cat of schema.categories) {
    const target: SettingsCategory = { id: cat.id, label: cat.label, sections: [] }
    for (const src of cat.sections) {
      let id = src.id
      for (let n = 2; seen.has(id); n++) id = `${src.id}-${n}`
      seen.add(id)
      const section: SettingsSection = { id, label: src.label, categoryId: cat.id, categoryLabel: cat.label, items: [] }
      for (const node of src.items as Node[]) {
        if (node.type === "row") {
          const nodes = node.children.filter(shown)
          if (!nodes.length) continue
          section.items.push({ kind: "row", keys: nodes.map((n) => n.name), node, nodes })
          for (const child of nodes) byKey.set(child.name, { node: child, section })
        } else if (node.type === "markdown" || node.type === "html" || node.type === "separator") {
          section.items.push({ kind: node.type, node } as SettingItem)
        } else if (shown(node)) {
          section.items.push({ kind: "setting", key: node.name, node })
          byKey.set(node.name, { node, section })
        }
      }
      if (section.items.some((it) => it.kind === "setting" || it.kind === "row")) {
        target.sections.push(section)
        sections.push(section)
      }
    }
    if (target.sections.length) categories.push(target)
  }
  return { categories, sections, byKey }
}

export function settingInputs(schema: SettingsSchema): SettingNode[] {
  const out: SettingNode[] = []
  const visit = (node: Node) => {
    if (isInput(node)) out.push(node as SettingNode)
    else if (node.type === "row") node.children.forEach(visit)
  }
  for (const cat of schema.categories) for (const sec of cat.sections) (sec.items as Node[]).forEach(visit)
  return out
}

const ENTITIES: Record<string, string> = { "&nbsp;": " ", "&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#39;": "'" }
export const htmlText = (html: string) => html.replace(/<[^>]*>/g, " ").replace(/&(?:nbsp|amp|lt|gt|quot|#39);/g, (m) => ENTITIES[m] ?? m).replace(/\s+/g, " ").trim()
export const searchTerms = (query: string) => query.toLowerCase().split(/\s+/).filter(Boolean)

export type Translate = (text: string) => string

export function settingHaystack(node: SettingNode, translate: Translate): string {
  const parts: string[] = [node.name, node.name.replace(/_/g, " ")]
  const add = (text: string | null | undefined) => {
    if (!text) return
    parts.push(text)
    const tr = translate(text)
    if (tr !== text) parts.push(tr)
  }
  add(node.label)
  add(node.info)
  node.notes?.forEach(add)
  node.links?.forEach((l) => add(l.label))
  if (node.default_order) parts.push(...node.default_order)
  if (node.html) {
    parts.push(htmlText(node.html))
    const tr = translate(node.html)
    if (tr !== node.html) parts.push(htmlText(tr))
  }
  if ((node.type === "choice" || node.type === "multichoice") && node.choices) {
    node.choices.forEach((c) => add(c.label))
    Object.values(node.choice_hints ?? {}).forEach(add)
  }
  return parts.join("\n").toLowerCase()
}

export type FilterMode = "all" | "changed" | "unsaved" | "pinned"
export const FILTER_MODES: readonly FilterMode[] = ["all", "changed", "unsaved", "pinned"]
export type FilterState = {
  query: string
  mode: FilterMode
  values: Record<string, unknown>
  saved: Record<string, unknown>
  defaults: Record<string, Json> | undefined
  pinned?: ReadonlySet<string>
  translate: Translate
}

export const isChanged = (key: string, values: Record<string, unknown>, defaults: Record<string, Json> | undefined) =>
  Boolean(defaults && Object.hasOwn(defaults, key) && !jsonEqual(values[key], defaults[key]))
export const isUnsaved = (key: string, values: Record<string, unknown>, saved: Record<string, unknown>) =>
  Object.hasOwn(values, key) && !jsonEqual(values[key], saved[key])
export const unsavedKeys = (values: Record<string, unknown>, saved: Record<string, unknown>, known?: ReadonlySet<string>) =>
  Object.keys(values).filter((k) => (!known || known.has(k)) && isUnsaved(k, values, saved))

export type FilteredSection = SettingsSection & { visible: SettingItem[]; count: number }

const haystacks = new WeakMap<SettingNode, { translate: Translate; text: string }>()
function cachedHaystack(node: SettingNode, translate: Translate): string {
  const hit = haystacks.get(node)
  if (hit && hit.translate === translate) return hit.text
  const text = settingHaystack(node, translate)
  haystacks.set(node, { translate, text })
  return text
}

export function filterSettings(index: SettingsIndex, filter: FilterState): FilteredSection[] {
  const terms = searchTerms(filter.query)
  const filtering = terms.length > 0 || filter.mode !== "all"
  const keep = (node: SettingNode, sec: SettingsSection): boolean => {
    if (filter.mode === "changed" && !isChanged(node.name, filter.values, filter.defaults)) return false
    if (filter.mode === "unsaved" && !isUnsaved(node.name, filter.values, filter.saved)) return false
    if (filter.mode === "pinned" && !filter.pinned?.has(node.name)) return false
    if (!terms.length) return true
    const ctx = `${sec.label}\n${filter.translate(sec.label)}\n${sec.categoryLabel}\n${filter.translate(sec.categoryLabel)}`.toLowerCase()
    const hay = cachedHaystack(node, filter.translate)
    return terms.every((t) => hay.includes(t) || ctx.includes(t))
  }
  const out: FilteredSection[] = []
  for (const sec of index.sections) {
    if (!filtering) {
      const count = sec.items.reduce((n, it) => n + (it.kind === "setting" ? 1 : it.kind === "row" ? it.nodes.length : 0), 0)
      out.push({ ...sec, visible: sec.items, count })
      continue
    }
    const visible: SettingItem[] = []
    let count = 0
    for (const item of sec.items) {
      if (item.kind === "setting") {
        if (keep(item.node, sec)) { visible.push(item); count++ }
      } else if (item.kind === "row") {
        const nodes = item.nodes.filter((n) => keep(n, sec))
        if (nodes.length) {
          if (nodes.length === item.nodes.length) visible.push(item)
          else for (const n of nodes) visible.push({ kind: "setting", key: n.name, node: n })
          count += nodes.length
        }
      }
    }
    if (visible.length) out.push({ ...sec, visible, count })
  }
  return out
}

export type SettingsRowItem =
  | { kind: "category"; id: string; label: string }
  | { kind: "section"; id: string; label: string; categoryLabel: string; count: number }
  | { kind: "item"; sectionId: string; item: SettingItem }

export function flattenRows(sections: readonly FilteredSection[]): SettingsRowItem[] {
  const rows: SettingsRowItem[] = []
  let category: string | null = null
  for (const sec of sections) {
    if (sec.categoryId !== category) { category = sec.categoryId; rows.push({ kind: "category", id: sec.categoryId, label: sec.categoryLabel }) }
    rows.push({ kind: "section", id: sec.id, label: sec.label, categoryLabel: sec.categoryLabel, count: sec.count })
    for (const item of sec.visible) rows.push({ kind: "item", sectionId: sec.id, item })
  }
  return rows
}

export const sectionRowIndex = (rows: readonly SettingsRowItem[], sectionId: string) => rows.findIndex((r) => r.kind === "section" && r.id === sectionId)
export function sectionOfRow(rows: readonly SettingsRowItem[], index: number): string | null {
  for (let i = Math.max(0, index); i < rows.length; i++) {
    const r = rows[i]!
    if (r.kind === "section") return r.id
    if (r.kind === "item") return r.sectionId
  }
  return null
}
export const itemKey = (item: SettingItem, index: number) => (item.kind === "setting" ? `s:${item.key}` : item.kind === "row" ? `r:${item.keys.join(",")}` : `${item.kind}:${index}`)

// ── Import / export & localization template ──────────────────────────────────

export const EXPORT_FORMAT = "remi-settings"
export type SettingsExport = { format: typeof EXPORT_FORMAT; version: 1; exported_at: string; values: Record<string, unknown> }
export type ImportPlan = { changes: Record<string, unknown>; same: string[]; unknown: string[] }

export function exportSettings(values: Record<string, unknown>, defaults: Record<string, Json> | undefined, { all = false, now = new Date() } = {}): SettingsExport {
  const out: Record<string, unknown> = {}
  for (const key of Object.keys(values).sort()) if (all || !defaults || isChanged(key, values, defaults)) out[key] = values[key]
  return { format: EXPORT_FORMAT, version: 1, exported_at: now.toISOString(), values: out }
}

export function planImport(text: string, current: Record<string, unknown>, editable: ReadonlySet<string>): ImportPlan {
  let data: unknown
  try { data = JSON.parse(text) } catch { throw new Error("The file is not JSON.") }
  if (!data || typeof data !== "object" || Array.isArray(data)) throw new Error("The file does not contain settings.")
  const rec = data as Record<string, unknown>
  const values = rec.format === EXPORT_FORMAT && rec.values && typeof rec.values === "object" ? (rec.values as Record<string, unknown>) : rec
  const plan: ImportPlan = { changes: {}, same: [], unknown: [] }
  for (const [k, v] of Object.entries(values)) {
    if (!editable.has(k)) plan.unknown.push(k)
    else if (jsonEqual(v, current[k])) plan.same.push(k)
    else plan.changes[k] = v
  }
  return plan
}

const chromeCatalogs = import.meta.glob<Record<string, string>>("../../locales/*.json", { import: "default" })

export function settingsStrings(schema: SettingsSchema): string[] {
  const out: string[] = []
  const add = (text: unknown) => { if (typeof text === "string" && text.trim()) out.push(text) }
  const visit = (node: Node) => {
    const it = node as Node & { label?: unknown; info?: unknown; notes?: unknown[]; links?: { label: string }[]; choices?: { label: string }[]; children?: Node[]; text?: unknown; html?: unknown }
    add(it.label)
    add(it.info)
    it.notes?.forEach(add)
    it.links?.forEach((l) => add(l.label))
    it.choices?.forEach((c) => add(c.label))
    if (node.type === "html" || node.type === "markdown") add(it.text)
    add(it.html)
    it.children?.forEach(visit)
  }
  for (const cat of schema.categories) {
    add(cat.label)
    for (const sec of cat.sections) { add(sec.label); (sec.items as Node[]).forEach(visit) }
  }
  return out
}

export function buildTemplate(keys: Iterable<string>, translate: (key: string) => string | undefined): Record<string, string> {
  return Object.fromEntries([...new Set(keys)].filter((k) => k.trim()).sort((a, b) => a.localeCompare(b, "en")).map((k) => [k, translate(k) ?? ""]))
}

export async function downloadLocalizationTemplate(schema: SettingsSchema | null): Promise<number> {
  const lng = i18n.language
  const loader = chromeCatalogs["../../locales/zh-CN.json"]
  const [chrome, server] = await Promise.all([loader ? loader() : Promise.resolve({}), api.i18n("zh_CN").catch(() => ({}))])
  const keys = [...Object.keys(chrome), ...Object.keys(server), ...(schema ? settingsStrings(schema) : [])]
  const template = buildTemplate(keys, (k) => {
    if (lng === DEFAULT_LOCALE) return undefined
    const v = i18n.getResource(lng, "chrome", k) ?? i18n.getResource(lng, "server", k)
    return typeof v === "string" ? v : undefined
  })
  downloadJson(template, `localization-${lng === DEFAULT_LOCALE ? "template" : lng}.json`)
  return Object.keys(template).length
}
