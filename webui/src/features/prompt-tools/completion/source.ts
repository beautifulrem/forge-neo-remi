/** Lazy tag/network/wildcard CodeMirror completion source backed by `/api/v2/prompt-tools/complete`. */
import { type Completion, type CompletionContext, type CompletionResult, startCompletion } from "@codemirror/autocomplete"
import type { EditorView } from "@codemirror/view"
import { api } from "@/api/endpoints"
import { completionAcceptKey, type DecoratedCompletion } from "@/features/prompt-editor/completion-registry"
import { promptKind, type PromptScope, promptScope } from "@/features/prompt-editor/facets"
import { i18n, t } from "@/i18n"
import { cn } from "@/lib/utils"
import { type CompletionItem, type CompletionQuery, loadConfig, type PromptToolsConfig, promptToolsApi } from "../api"
import { categoryClass, categoryName, compactCount } from "./colors"
import { type CompletionTarget, completionTarget, tokenEnd } from "./context"
import { commonPrefix, insertion } from "./insert"

export const FETCH_DELAY_MS = 40
const cache = new Map<string, { at: number; items: CompletionItem[] }>()
export const clearCompletionCache = () => cache.clear()

async function fetchItems(query: CompletionQuery, context: CompletionContext, delay: number): Promise<CompletionItem[] | null> {
  const key = JSON.stringify([query.mode, query.q, query.negative, query.wildcard ?? "", query.limit ?? 0])
  const hit = cache.get(key)
  if (hit && Date.now() - hit.at <= 60_000) {
    cache.delete(key)
    cache.set(key, hit)
    return hit.items
  }
  if (delay > 0) await new Promise((r) => setTimeout(r, delay))
  if (context.aborted) return null
  const controller = new AbortController()
  context.addEventListener("abort", () => controller.abort(), { onDocChange: true })
  try {
    const items = await promptToolsApi.complete(query, controller.signal)
    cache.set(key, { at: Date.now(), items })
    while (cache.size > 400) cache.delete(cache.keys().next().value!)
    return items
  } catch {
    return null
  }
}

export function activeIn(scope: PromptScope, config: PromptToolsConfig): boolean {
  const { txt2img, img2img, third_party } = config.tags
  return (scope.form !== "txt2img" || txt2img) && (scope.form !== "img2img" || img2img) && (!scope.extension || third_party)
}

function enabled(target: CompletionTarget, { tags }: PromptToolsConfig): boolean {
  if (target.mode === "wildcard" || target.mode === "wildcard-value") return tags.wildcards
  if (target.mode === "lora") return tags.loras
  if (target.mode === "embedding") return tags.embeddings
  if (target.mode === "chant") return tags.chants
  return target.mode === "network" ? tags.loras || tags.embeddings || tags.chants : true
}

function el(tag: string, className: string, text?: string): HTMLElement {
  const node = document.createElement(tag)
  node.className = className
  if (text !== undefined) node.textContent = text
  return node
}

const TYPE_LABELS: Partial<Record<CompletionItem["type"], string>> = { lora: "LoRA", embedding: "Embedding", chant: "Chant", wildcard: "Wildcard" }

function decoration(item: CompletionItem): Node {
  const box = el("span", "ml-auto flex min-w-0 shrink-0 items-center gap-2 pl-3 text-xs text-muted-foreground")
  if (item.translation) box.append(el("span", "max-w-40 truncate", item.translation))
  if (item.uses) box.append(el("span", "size-1.5 shrink-0 rounded-full bg-primary/70"))
  const kind = TYPE_LABELS[item.type]
  if (kind) box.append(el("span", "rounded bg-muted px-1 py-px text-[0.625rem] leading-tight font-medium", t(TYPE_LABELS[item.type]!)))
  if (item.count) box.append(el("span", "tabular min-w-10 text-right", compactCount(item.count)))
  return box
}

function info(item: CompletionItem, { tags }: PromptToolsConfig): (() => Node) | undefined {
  const rows: [string, string][] = []
  const cat = categoryName(tags.source, item.category)
  if ((item.type === "tag" || item.type === "extra") && cat) rows.push([t("Category"), cat])
  if (item.count) rows.push([t("Posts"), item.count.toLocaleString(i18n.language)])
  if (item.alias) rows.push([t("Alias"), item.alias])
  if (item.translation) rows.push([t("Translation"), item.translation])
  if (item.meta && item.type !== "wildcard") rows.push([item.type === "lora" ? t("Base model") : item.type === "wildcard-value" ? t("Wildcard") : t("Note"), item.meta])
  if (item.weight !== null && item.weight !== undefined) rows.push([t("Weight"), String(item.weight)])
  if (item.keywords) rows.push([t("Activation text"), item.keywords])
  if (item.uses) rows.push([t("Uses"), String(item.uses)])
  const chant = item.type === "chant" ? item.text : null
  if (!rows.length && !item.preview && !item.description && !chant) return undefined
  return () => {
    const box = el("div", "flex max-w-72 flex-col gap-2 p-1 text-xs")
    if (item.preview) {
      const img = el("img", "max-h-48 w-full rounded-md bg-checker object-contain") as HTMLImageElement
      img.src = api.thumbUrl(item.preview, 256)
      img.alt = ""
      img.loading = "lazy"
      box.append(img)
    }
    if (item.description) box.append(el("p", "line-clamp-4 text-muted-foreground", item.description))
    if (chant) box.append(el("p", "line-clamp-6 font-mono text-[0.6875rem] break-words", chant))
    if (rows.length) {
      const dl = el("dl", "grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5")
      for (const [k, v] of rows) dl.append(el("dt", "text-muted-foreground", k), el("dd", "min-w-0 break-words", v))
      box.append(dl)
    }
    if (tags.wiki_links && (item.type === "tag" || item.type === "extra")) {
      const a = el("a", "text-primary underline-offset-2 hover:underline", t("Open the wiki page")) as HTMLAnchorElement
      a.href = tags.source === "e621" ? `https://e621.net/wiki_pages/show_or_new?title=${encodeURIComponent(item.text)}` : `https://danbooru.donmai.us/wiki_pages/${encodeURIComponent(item.text)}`
      a.target = "_blank"
      a.rel = "noreferrer noopener"
      box.append(a)
    }
    return box
  }
}

function labelOf(item: CompletionItem, { tags }: PromptToolsConfig): string {
  if (item.type === "tag" || item.type === "extra") {
    const raw = tags.only_alias && item.alias ? item.alias : item.text
    return tags.replace_underscores && !tags.underscore_exclusions.includes(raw) ? raw.replaceAll("_", " ") : raw
  }
  if (item.type === "wildcard") return `__${item.text}__`
  return item.label ?? item.text
}

function applyItem(view: EditorView, item: CompletionItem, config: PromptToolsConfig, common: string | undefined) {
  const doc = view.state.doc.toString()
  const target = completionTarget(doc, view.state.selection.main.head)
  if (!target) return
  const res = insertion({ doc, target, to: tokenEnd(doc, target), item, settings: config.tags, key: completionAcceptKey(), common })
  view.dispatch({ changes: res.changes, selection: { anchor: res.cursor }, userEvent: "input.complete", scrollIntoView: true })
  if (!(item.type === "wildcard" && !res.changes.at(-1)!.insert.endsWith("__"))) {
    const name = item.type === "lora" || item.type === "chant" ? (item.label ?? item.text) : item.text
    void promptToolsApi.recordUse({ name, type: item.type, negative: view.state.facet(promptKind) === "negative" }).catch(() => {})
  }
  if (res.reopen) queueMicrotask(() => startCompletion(view))
}

export function matchRanges(label: string, query: string): number[] {
  const needle = query.replace(/^\*/, "").replace(/\\/g, "").trim().toLowerCase().replace(/_/g, " ")
  if (!needle) return []
  const at = label.toLowerCase().replace(/_/g, " ").indexOf(needle)
  return at < 0 ? [] : [at, at + needle.length]
}

export async function promptToolsCompletions(context: CompletionContext): Promise<CompletionResult | null> {
  const config = await loadConfig()
  if (!config?.tags.enabled || context.aborted) return null
  const negative = context.state.facet(promptKind) === "negative"
  if ((negative && !config.tags.negative) || !activeIn(context.state.facet(promptScope), config)) return null
  const target = completionTarget(context.state.doc.toString(), context.pos)
  if (!target || !enabled(target, config) || (target.mode === "tag" && !target.query.trim() && !context.explicit)) return null
  const items = await fetchItems({ mode: target.mode, q: target.query, negative, limit: target.mode === "tag" ? config.tags.max_results : undefined, wildcard: target.wildcard }, context, config.tags.delay ?? FETCH_DELAY_MS)
  if (!items?.length || context.aborted) return null
  const common = target.mode === "wildcard" ? commonPrefix(items.map((it) => it.text)) : undefined
  const options: Completion[] = items.map((item): DecoratedCompletion => ({
    label: labelOf(item, config),
    detail: item.alias ? (config.tags.only_alias ? undefined : `← ${item.alias}`) : item.type === "lora" && item.label && item.label !== item.text ? item.text : undefined,
    info: info(item, config),
    className: cn("flex items-center", item.type === "tag" || item.type === "extra" ? categoryClass(config.tags.source, item.category) : ""),
    decorate: () => decoration(item),
    apply: (view) => applyItem(view, item, config, common),
  }))
  return { from: target.from, to: context.pos, options, filter: false, getMatch: (c) => matchRanges(c.label, target.query) }
}
