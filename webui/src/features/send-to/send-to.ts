/** "Send to" and reference-append delivery into generation forms, waiting for schema load when needed. */
import { clientOption } from "@/api/app-options"
import { api } from "@/api/endpoints"
import type { FormTab, ParamValues } from "@/api/types"
import { currentRoute, navigate, type Route, routeKey } from "@/app/router"
import { applyPaste, type PasteEntry, type PasteFilter, type PasteResult, parsedEntries, planEntries } from "@/features/infotext/paste"
import { runChangeEffects } from "@/ui/actions"
import type { FormIndex } from "@/ui/form-index"
import { getFormStore } from "@/ui/form-store"
import { describeFile } from "@/ui/uploads"

export type SendTarget = "txt2img" | "img2img" | "inpaint" | "extras"
export type SendItem = { fileId?: string | null; infotext?: string | null; width?: number | null; height?: number | null }
export type ReferenceTarget = { owner: string; param: string; enableParam?: string }
export type AppendReferenceResult = { tab: "txt2img" | "img2img" | null; owner: string | null; added: number; total: number; locked: string[] }

const KEEPS_VALUES: ReadonlySet<FormTab> = new Set(["txt2img", "img2img", "extras"])
const NONE: AppendReferenceResult = { tab: null, owner: null, added: 0, total: 0, locked: [] }
type Pending<T> = { unsubscribe: () => void; resolve: (value: T) => void }
const pending = new Map<FormTab, Pending<PasteResult>>()
const pendingRefs = new Map<"txt2img" | "img2img", Pending<AppendReferenceResult>>()

export const formOf = (target: SendTarget): FormTab => (target === "inpaint" ? "img2img" : target)
export const routeOf = (tab: FormTab): Route => (tab === "extras" ? { name: "extras" } : { name: "generate", tab })

export function imageEntry(target: SendTarget, fileId: string): PasteEntry | null {
  if (target === "img2img") return { owner: "core", values: { init_img: fileId, mode: "img2img" } }
  if (target === "inpaint") return { owner: "core", values: { init_img: fileId, mode: "Inpaint" } }
  if (target === "extras") return { owner: "core", values: { image: fileId, mode: "Single Image" } }
  return null
}

export function withLayersCleared(index: FormIndex, entries: readonly PasteEntry[]): PasteEntry[] {
  return entries.map((entry) => {
    const cleared: ParamValues = {}
    for (const [name, node] of index.inputs.get(entry.owner) ?? []) {
      if (node.type === "image" && node.source && node.source in entry.values && !(name in entry.values)) cleared[name] = null
    }
    return Object.keys(cleared).length > 0 ? { owner: entry.owner, values: { ...entry.values, ...cleared } } : entry
  })
}

function whenLoaded<K extends FormTab, T>(
  slot: Map<K, Pending<T>>,
  tab: K,
  readyWhenOffscreen: boolean,
  onReady: () => T,
  cancelled: T,
): Promise<T> {
  const store = getFormStore(tab)
  const onScreen = routeKey(currentRoute()) === routeKey(routeOf(tab))
  if (store.getState().revision > 0 && (onScreen || readyWhenOffscreen)) {
    slot.get(tab)?.unsubscribe()
    slot.delete(tab)
    const result = onReady()
    if (!onScreen) navigate(routeOf(tab))
    return Promise.resolve(result)
  }
  const prev = slot.get(tab)
  prev?.unsubscribe()
  prev?.resolve(cancelled)
  return new Promise<T>((resolve) => {
    const unsubscribe = store.subscribe((s, prior) => {
      if (s.revision === prior.revision) return
      unsubscribe()
      slot.delete(tab)
      resolve(onReady())
    })
    slot.set(tab, { unsubscribe, resolve })
    navigate(routeOf(tab))
  })
}

export function deliver(tab: FormTab, entries: readonly PasteEntry[], filter: PasteFilter = {}): Promise<PasteResult> {
  return whenLoaded(
    pending,
    tab,
    KEEPS_VALUES.has(tab),
    () => {
      const store = getFormStore(tab)
      const { index } = store.getState()
      return applyPaste({ store, tab }, planEntries(index, withLayersCleared(index, entries), filter).entries)
    },
    { count: 0, locked: [] },
  )
}

export const sendFilter = (): PasteFilter => ({
  seed: clientOption("send_seed"),
  size: clientOption("send_size"),
  cfg: clientOption("send_cfg"),
})

export async function sendTo(target: SendTarget, item: SendItem, filter: PasteFilter = sendFilter()): Promise<PasteResult> {
  const tab = formOf(target)
  let parsed: Awaited<ReturnType<typeof api.parseInfotext>> | null = null
  if (item.infotext && tab !== "extras") {
    try {
      parsed = await api.parseInfotext(item.infotext, tab)
    } catch (error) {
      if (!item.fileId) throw error
    }
  }
  const entries = parsed ? parsedEntries(parsed) : []
  const image = item.fileId ? imageEntry(target, item.fileId) : null
  if (image && item.fileId) {
    entries.push(image)
    describeFile(item.fileId, item)
  }
  return deliver(tab, entries, filter)
}

export function findReferenceTarget(index: FormIndex): ReferenceTarget | null {
  let fallback: ReferenceTarget | null = null
  for (const [owner, nodes] of index.inputs) {
    if (owner === "core") continue
    const isStitch = /image_?stitch/i.test(owner)
    const refNode = nodes.get("references")
    const entry = refNode?.type === "image_list" ? (["references", refNode] as const) : isStitch ? [...nodes.entries()].find(([, n]) => n.type === "image_list") : undefined
    if (!entry) continue
    const target: ReferenceTarget = { owner, param: entry[0], enableParam: nodes.get("enable")?.type === "toggle" ? "enable" : undefined }
    if (isStitch) return target
    fallback ??= target
  }
  return fallback
}

function applyReferences(tab: "txt2img" | "img2img", items: readonly SendItem[]): AppendReferenceResult {
  const store = getFormStore(tab)
  const state = store.getState()
  const target = findReferenceTarget(state.index)
  if (!target) return { ...NONE, tab }

  const raw = state.values[target.owner]?.[target.param]
  const existing = Array.isArray(raw) ? raw.filter((v): v is string => typeof v === "string" && v.length > 0) : []
  const seen = new Set(existing)
  const incoming: string[] = []
  for (const item of items) {
    if (!item.fileId || seen.has(item.fileId)) continue
    seen.add(item.fileId)
    incoming.push(item.fileId)
    describeFile(item.fileId, item)
  }

  const nextList = [...existing, ...incoming]
  const changed: string[] = []
  const kept = incoming.length > 0 ? state.setValues(target.owner, { [target.param]: nextList }, { quiet: true }) : []
  const listKept = kept.includes(target.param)
  if (incoming.length > 0 && !listKept) changed.push(target.param)
  if (!listKept && target.enableParam && !state.values[target.owner]?.[target.enableParam]) {
    if (state.setValues(target.owner, { [target.enableParam]: true }, { quiet: true }).length > 0) kept.push(target.enableParam)
    else changed.push(target.enableParam)
  }

  if (changed.length > 0) {
    const reveal = state.index.reveal.get(target.owner)?.get(target.param)
    for (const key of reveal?.open ?? []) state.setOpen(key, true)
    for (const [key, value] of reveal?.tabs ?? []) state.setTab(key, value)
    runChangeEffects({ store, tab }, target.owner, changed)
  }

  return {
    tab,
    owner: target.owner,
    added: listKept ? 0 : incoming.length,
    total: listKept ? existing.length : nextList.length,
    locked: kept.map((name) => `${target.owner}.${name}`),
  }
}

export function sendToReference(items: readonly SendItem[], preferredTab?: "txt2img" | "img2img"): Promise<AppendReferenceResult> {
  const route = currentRoute()
  const tab: "txt2img" | "img2img" = preferredTab ?? (route.name === "generate" ? route.tab : "txt2img")
  const valid = items.filter((item) => Boolean(item.fileId))
  return valid.length === 0 ? Promise.resolve(NONE) : whenLoaded(pendingRefs, tab, true, () => applyReferences(tab, valid), NONE)
}
