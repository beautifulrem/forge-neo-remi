/** Network card actions, browser settings, item/grid geometry, and metadata sidecar draft helpers. */
import { useQuery } from "@tanstack/react-query"
import { Box, Contrast, type IconComponent, Layers, Type } from "@/components/icons"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { clientOption, useClientOption } from "@/api/app-options"
import { api } from "@/api/endpoints"
import { bootstrapQuery, keys, queryClient } from "@/api/queries"
import type { Bootstrap, NetworkItem, NetworkKind, NetworkMeta } from "@/api/types"
import { failureText } from "@/features/errors/error-text"
import { copyText } from "@/features/gallery/files"
import { checkpointLabel, fileName, MODEL_OPTION_KEYS, presetLabel, writeModules } from "@/features/model-bar/model-options"
import { t } from "@/i18n"
import { isInPrompt } from "./prompt-insert"
import { planInsertion, readPrompts, useFormPrompts, writePrompts } from "./prompt-target"
import type { CardSize, PromptTarget, SortKey, SortOrder, ViewMode } from "./store"

export type MenuAnchor = HTMLElement | { x: number; y: number; element: HTMLElement }
export const THUMB_WIDTHS = [64, 128, 192, 256, 320, 384, 512, 768, 1024] as const
export const thumbWidth = (pixels: number): number => THUMB_WIDTHS.find((w) => w >= pixels) ?? 1024
export const isEditable = (item: Pick<NetworkItem, "editable">) => item.editable !== false
export const KIND_ICON: Record<string, IconComponent> = { lora: Layers, embeddings: Type, checkpoints: Box, vae: Contrast, text_encoders: Type }

export function useArchLabel() {
  const { t: tr } = useTranslation()
  return (arch: string | null | undefined) => (!arch || arch === "unknown" ? tr("Unknown") : presetLabel(arch))
}

export const CARD_MIN_WIDTH: Record<CardSize, number> = { s: 120, m: 164, l: 224 }
export const GAP = 10
export const LIST_ROW = 56
export const MAX_MOUNTED = 60
export const CARD_RATIO = 4 / 3
export type GridLayout = { columns: number; cellWidth: number; cellHeight: number; rowHeight: number; overscan: number }
const clamp = (v: number, min: number, max: number) => Math.min(max, Math.max(min, v))

export function gridLayout(width: number, height: number, view: ViewMode, size: CardSize): GridLayout {
  const usable = Math.max(0, width)
  if (view === "list") {
    const visible = Math.ceil(Math.max(height, LIST_ROW) / LIST_ROW) + 1
    return { columns: 1, cellWidth: usable, cellHeight: LIST_ROW - 4, rowHeight: LIST_ROW, overscan: clamp(Math.floor((MAX_MOUNTED - visible) / 2), 0, 6) }
  }
  const columns = Math.max(1, Math.floor((usable + GAP) / (CARD_MIN_WIDTH[size] + GAP)))
  const cellWidth = Math.max(48, (usable - GAP * (columns - 1)) / columns)
  const cellHeight = Math.round(cellWidth * CARD_RATIO)
  const rowHeight = cellHeight + GAP
  const visibleRows = Math.ceil(Math.max(height, rowHeight) / rowHeight) + 1
  return { columns, cellWidth, cellHeight, rowHeight, overscan: clamp(Math.floor((MAX_MOUNTED / columns - visibleRows) / 2), 0, 2) }
}

export function moveIndex(key: string, index: number, count: number, columns: number, pageRows: number): number | null {
  if (count === 0) return null
  const at = index < 0 ? 0 : index
  const moves: Record<string, number> = { ArrowLeft: at - 1, ArrowRight: at + 1, ArrowUp: at - columns, ArrowDown: at + columns, PageUp: at - columns * pageRows, PageDown: at + columns * pageRows, Home: 0, End: count - 1 }
  if (!(key in moves)) return null
  return index < 0 ? (key === "End" ? count - 1 : 0) : clamp(moves[key]!, 0, count - 1)
}

export type Draft = { description: string; sdVersion: string; activation: string; weight: number; negative: string; tags: string; notes: string; modules: string[] }
export const PREFERRED_WEIGHT_LIMIT = 100
const str = (v: unknown) => (typeof v === "string" ? v : "")

export function draftFrom(meta: Pick<NetworkMeta, "user_metadata" | "description"> & Partial<Pick<NetworkMeta, "preferred_modules">>): Draft {
  const u = meta.user_metadata
  const weight = Number(u["preferred weight"])
  return {
    description: str(u.description),
    sdVersion: str(u["sd version"]) || "Unknown",
    activation: str(u["activation text"]),
    weight: Number.isFinite(weight) ? weight : 0,
    negative: str(u["negative text"]),
    tags: Array.isArray(u.tags) ? u.tags.map(String).join(", ") : str(u.tags),
    notes: str(u.notes),
    modules: meta.preferred_modules ?? [],
  }
}

export function patchFrom(draft: Draft, fields: readonly string[]): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  const set = (key: string, value: unknown) => { if (fields.includes(key)) out[key] = value }
  const tags = draft.tags.split(",").map((tag) => tag.trim()).filter(Boolean)
  set("description", draft.description.trim() ? draft.description : null)
  set("sd version", draft.sdVersion === "Unknown" ? null : draft.sdVersion)
  set("activation text", draft.activation.trim() || null)
  set("preferred weight", draft.weight || null)
  set("negative text", draft.negative.trim() || null)
  set("tags", tags.length ? tags : null)
  set("notes", draft.notes.trim() ? draft.notes : null)
  set("vae_te", draft.modules.length ? draft.modules : null)
  return out
}

const SORT_FIELDS: Record<string, SortKey> = { Path: "path", Name: "name", "Date Created": "created", "Date Modified": "date" }
export const separatorOf = (options: Record<string, unknown> | undefined) => (typeof options?.extra_networks_add_text_separator === "string" ? options.extra_networks_add_text_separator : " ")
export const defaultSortOf = (options: Record<string, unknown> | undefined): { sort: SortKey; order: SortOrder } => {
  const field = options?.extra_networks_card_order_field
  return { sort: (typeof field === "string" && SORT_FIELDS[field]) || "path", order: options?.extra_networks_card_order === "Descending" ? "desc" : "asc" }
}

export function useNetworkSettings() {
  const { data } = useQuery(bootstrapQuery)
  const options = data?.options as Record<string, unknown> | undefined
  return {
    separator: separatorOf(options),
    presetFilter: options?.lora_preset_filter === true,
    defaultSort: defaultSortOf(options),
    canOpenFolders: Boolean(data?.features.includes("folders.open")),
  }
}

export function selectCheckpoint(title: string, modules: readonly string[] = []) {
  const patch: Record<string, unknown> = { [MODEL_OPTION_KEYS.checkpoint]: title }
  if (modules.length) patch[MODEL_OPTION_KEYS.modules] = [...modules]
  queryClient.setQueryData<Bootstrap>(keys.app, (d) => (d ? { ...d, options: { ...d.options, ...patch } } : d))
  void api.patchOptions(patch).catch((e: unknown) => toast.error(t("Could not change the model settings"), { description: failureText(e) })).finally(() => void queryClient.invalidateQueries({ queryKey: keys.app }))
}

export function toggleModule(name: string): boolean {
  const current = clientOption("forge_additional_modules").map(fileName)
  const added = !current.includes(name)
  writeModules(added ? [...current, name] : current.filter((m) => m !== name))
  return added
}

export type ApplyOutcome = { added: boolean; target?: PromptTarget | "both" } | null

export function applyItem(item: NetworkItem, kind: Pick<NetworkKind, "action" | "negative">, form: string, target: PromptTarget): ApplyOutcome {
  if (kind.action === "checkpoint") return item.value ? (selectCheckpoint(item.value, item.preferred_modules ?? []), { added: true }) : null
  if (kind.action === "module") return item.value ? { added: toggleModule(item.value) } : null
  if (kind.action !== "prompt") return null
  const sep = separatorOf(queryClient.getQueryData<Bootstrap>(keys.app)?.options as Record<string, unknown> | undefined)
  const plan = planInsertion(readPrompts(form), item, { negativeAllowed: kind.negative, target, separator: sep })
  if (!plan || !writePrompts(form, plan.changes)) return null
  const changed = Object.keys(plan.changes)
  return { added: plan.added, target: changed.length > 1 ? "both" : (changed[0] as PromptTarget) }
}

export function useActiveTest(kind: Pick<NetworkKind, "action" | "negative"> | undefined, form: string): (item: NetworkItem) => boolean {
  const prompts = useFormPrompts(form)
  const checkpoint = useClientOption("sd_model_checkpoint")
  const modules = useClientOption("forge_additional_modules")
  if (!kind) return () => false
  if (kind.action === "checkpoint") {
    const current = checkpoint ? checkpointLabel(checkpoint) : null
    return (item) => Boolean(item.value && current && (item.value === checkpoint || checkpointLabel(item.value) === current))
  }
  if (kind.action === "module") {
    const names = new Set(modules.map(fileName))
    return (item) => Boolean(item.value && names.has(item.value))
  }
  if (kind.action !== "prompt") return () => false
  return (item) => isInPrompt(prompts.positive, item.prompt) || (kind.negative && isInPrompt(prompts.negative, item.prompt))
}

export async function copyPath(item: NetworkItem) {
  if (await copyText(item.path)) toast.success(t("Path copied"), { description: item.path })
  else toast.error(t("Could not copy to the clipboard"))
}

export async function openFolder(item: NetworkItem) {
  try { await api.networks.openFolder(item.kind, item.name) }
  catch (error) { toast.error(t("Could not open the folder"), { description: failureText(error) }) }
}
