/** Extensions page logic, queries, index filtering/sorting, staged edits, and concurrent update checks. */
import { queryOptions } from "@tanstack/react-query"
import { create } from "zustand"
import { api } from "@/api/endpoints"
import type { components } from "@/api/gen/schema"
import { ApiError } from "@/api/http"
import { queryClient } from "@/api/queries"
import { errorText, type StatusTexts } from "@/features/errors/error-text"

type Schemas = components["schemas"]
export type ExtensionInfo = Schemas["ExtensionInfo"]
export type ExtensionList = Schemas["ExtensionList"]
export type IndexEntry = Schemas["IndexEntry"]
export type ExtensionIndex = Schemas["ExtensionIndex"]
export type ConfigStateDetail = Schemas["ConfigStateDetail"]
export type BackupRepo = { commit_hash?: string | null; branch?: string | null; enabled?: boolean } | null | undefined
export type Translate = (key: string, options: Record<string, unknown>) => string

export const extensionKeys = {
  installed: ["extensions", "installed"] as const,
  index: (url: string) => ["extensions", "index", url] as const,
  states: ["extensions", "states"] as const,
  state: (id: string) => ["extensions", "states", id] as const,
}

export const installedQuery = queryOptions({ queryKey: extensionKeys.installed, queryFn: ({ signal }) => api.extensions.list(signal), staleTime: 30_000 })
export const statesQuery = queryOptions({ queryKey: extensionKeys.states, queryFn: ({ signal }) => api.extensions.states.list(signal) })
export const stateQuery = (id: string) => queryOptions({ queryKey: extensionKeys.state(id), queryFn: ({ signal }) => api.extensions.states.get(id, signal) })

export function putExtension(info: ExtensionInfo) {
  queryClient.setQueryData<ExtensionList>(extensionKeys.installed, (list) => (list ? { ...list, items: list.items.map((it) => (it.name === info.name ? info : it)) } : list))
}

const norm = (v: string | null | undefined) => v || null
export const backupDiffers = (saved: BackupRepo, current: BackupRepo): boolean =>
  !saved || !current || norm(saved.commit_hash) !== norm(current.commit_hash) || norm(saved.branch) !== norm(current.branch) || Boolean(saved.enabled) !== Boolean(current.enabled)

export function adminErrorMessage(error: unknown, t: Translate, texts?: StatusTexts): string {
  if (error instanceof ApiError && error.detail && typeof error.detail === "object") {
    const { template, params } = error.detail as { template?: unknown; params?: unknown }
    if (typeof template === "string" && template) {
      return t(template, params && typeof params === "object" && !Array.isArray(params) ? (params as Record<string, unknown>) : {})
    }
  }
  return errorText(error, texts)
}

const GIT_URL = /^(https?|ssh|git):\/\/\S+$|^git@[^\s:]+:\S+$/
const DIRNAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$/
export const isGitUrl = (url: string) => GIT_URL.test(url.trim())
export const isValidDirname = (name: string) => DIRNAME.test(name)
export function dirnameFromUrl(url: string): string {
  const clean = url.trim().replace(/\/+$/, "").replace(/\.git$/, "")
  return clean.split("/").pop()?.split(":").pop() ?? ""
}

export const SORTS = ["newest", "oldest", "a-z", "z-a", "index", "updated", "created", "stars"] as const
export type IndexSort = (typeof SORTS)[number]
export const SORT_LABELS: Record<IndexSort, string> = {
  newest: "Newest first", oldest: "Oldest first", "a-z": "Name A–Z", "z-a": "Name Z–A",
  index: "Index order", updated: "Recently updated", created: "Recently created", stars: "Most stars",
}
export const DEFAULT_HIDDEN_TAGS = ["ads", "localization", "installed"]
export const RECENT_SINCE = "2025-01-01"
export type IndexFilter = { query: string; tags: ReadonlySet<string>; tagMode: "hide" | "show"; match: "any" | "all"; sort: IndexSort; recentOnly?: boolean }

export const isRecent = (entry: IndexEntry) => Boolean(entry.commit_time) && entry.commit_time!.slice(0, 10) > RECENT_SINCE
export function entryTags(entry: IndexEntry): string[] {
  const tags = entry.tags ?? []
  return entry.installed && !tags.includes("installed") ? [...tags, "installed"] : tags
}

function compare(sort: IndexSort): (a: IndexEntry, b: IndexEntry) => number {
  const tie = (a: IndexEntry, b: IndexEntry) => (a.order ?? 0) - (b.order ?? 0)
  const by = <T>(key: (e: IndexEntry) => T, rev: boolean) => (a: IndexEntry, b: IndexEntry) => {
    const x = key(a)
    const y = key(b)
    return ((x < y ? -1 : x > y ? 1 : 0) * (rev ? -1 : 1)) || tie(a, b)
  }
  const byDate = (key: (e: IndexEntry) => string | null | undefined, rev: boolean) => {
    const cmp = by((e) => key(e) ?? "", rev)
    return (a: IndexEntry, b: IndexEntry) => {
      const x = Boolean(key(a))
      const y = Boolean(key(b))
      return x !== y ? (x ? -1 : 1) : x ? cmp(a, b) : tie(a, b)
    }
  }
  const map: Record<IndexSort, (a: IndexEntry, b: IndexEntry) => number> = {
    newest: byDate((e) => e.added, true),
    oldest: byDate((e) => e.added, false),
    "a-z": by((e) => e.name.toLowerCase(), false),
    "z-a": by((e) => e.name.toLowerCase(), true),
    updated: byDate((e) => e.commit_time, true),
    created: byDate((e) => e.created_at, true),
    stars: by((e) => e.stars ?? 0, true),
    index: tie,
  }
  return map[sort]
}

export function filterIndex(items: readonly IndexEntry[], filter: IndexFilter): IndexEntry[] {
  const terms = filter.query.toLowerCase().split(/\s+/).filter(Boolean)
  return items
    .filter((entry) => {
      if (filter.recentOnly && !isRecent(entry)) return false
      if (filter.tags.size > 0) {
        const found = entryTags(entry).filter((tag) => filter.tags.has(tag)).length
        const has = filter.match === "any" ? found > 0 : found === filter.tags.size
        if (filter.tagMode === "hide" ? has : !has) return false
      }
      if (!terms.length) return true
      const hay = `${entry.name}\n${entry.description ?? ""}\n${entry.url}\n${entryTags(entry).join(" ")}`.toLowerCase()
      return terms.every((term) => hay.includes(term))
    })
    .sort(compare(filter.sort))
}

export function formatDate(value: string | null | undefined, locale?: string): string {
  if (!value) return ""
  const d = new Date(value)
  return Number.isNaN(d.getTime()) ? value : d.toLocaleDateString(locale, { year: "numeric", month: "short", day: "numeric" })
}

export type Staged = { enabled: Record<string, boolean>; update: string[] }
export const NO_CHANGES: Staged = { enabled: {}, update: [] }
export const isEnabled = (ext: ExtensionInfo, staged: Staged) => (Object.hasOwn(staged.enabled, ext.name) ? staged.enabled[ext.name]! : ext.enabled)
export function stageEnabled(staged: Staged, ext: ExtensionInfo, enabled: boolean): Staged {
  const next = { ...staged.enabled }
  if (enabled === ext.enabled) delete next[ext.name]
  else next[ext.name] = enabled
  return { ...staged, enabled: next }
}
export const stageUpdate = (staged: Staged, name: string, update: boolean): Staged => {
  const without = staged.update.filter((n) => n !== name)
  return { ...staged, update: update ? [...without, name] : without }
}
export const stagedCount = (staged: Staged) => Object.keys(staged.enabled).length + staged.update.length
export const disabledList = (items: readonly ExtensionInfo[], staged: Staged): string[] | null =>
  Object.keys(staged.enabled).length ? items.filter((ext) => !isEnabled(ext, staged)).map((ext) => ext.name) : null
export function pruneStaged(staged: Staged, items: readonly ExtensionInfo[]): Staged {
  const byName = new Map(items.map((ext) => [ext.name, ext]))
  const enabled = Object.fromEntries(Object.entries(staged.enabled).filter(([n, v]) => { const e = byName.get(n); return e && e.enabled !== v }))
  return { enabled, update: staged.update.filter((n) => byName.get(n)?.can_update) }
}

// ── Concurrent update checks ─────────────────────────────────────────────────

export type CheckProgress = { done: number; total: number; current: string[]; failed: string[] }
export type CheckResult = { total: number; checked: number; available: number; failed: string[]; busy?: boolean; cancelled?: boolean }
export const useUpdateCheck = create<{ progress: CheckProgress | null; controller: AbortController | null }>()(() => ({ progress: null, controller: null }))
export const stopUpdateCheck = () => useUpdateCheck.getState().controller?.abort()

export async function runChecks(
  names: readonly string[],
  check: (name: string) => Promise<unknown>,
  { concurrency = 4, onProgress, signal }: { concurrency?: number; onProgress?: (progress: CheckProgress) => void; signal?: AbortSignal } = {},
): Promise<string[]> {
  const queue = [...names]
  const progress: CheckProgress = { done: 0, total: names.length, current: [], failed: [] }
  const report = () => onProgress?.({ ...progress, current: [...progress.current], failed: [...progress.failed] })
  const worker = async () => {
    // oxlint-disable-next-line eslint/no-unmodified-loop-condition
    while (queue.length > 0 && !signal?.aborted) {
      const name = queue.shift()!
      progress.current.push(name)
      report()
      let ok = false
      try {
        await check(name)
        ok = true
      } catch {
        if (!signal?.aborted) progress.failed.push(name)
      }
      progress.current = progress.current.filter((n) => n !== name)
      if (ok || !signal?.aborted) progress.done++
      report()
    }
  }
  await Promise.all(Array.from({ length: Math.max(1, Math.min(concurrency, names.length)) }, worker))
  return progress.failed
}

export async function checkForUpdates(items: readonly ExtensionInfo[]): Promise<CheckResult> {
  if (useUpdateCheck.getState().controller) return { total: 0, checked: 0, available: 0, failed: [], busy: true }
  const names = items.filter((e) => e.enabled && e.remote && !e.builtin).map((e) => e.name)
  if (!names.length) return { total: 0, checked: 0, available: 0, failed: [] }
  const controller = new AbortController()
  let available = 0
  let checked = 0
  useUpdateCheck.setState({ controller, progress: { done: 0, total: names.length, current: [], failed: [] } })
  try {
    const failed = await runChecks(
      names,
      async (name) => {
        const info = await api.extensions.check(name, controller.signal)
        putExtension(info)
        checked++
        if (info.can_update) available++
      },
      { signal: controller.signal, onProgress: (progress) => useUpdateCheck.setState({ progress }) },
    )
    return { total: names.length, checked, available, failed, cancelled: controller.signal.aborted }
  } finally {
    useUpdateCheck.setState({ controller: null, progress: null })
  }
}
