/** Queue queries, status hooks, job actions, note formatting, and priority reorder planning. */
import { infiniteQueryOptions, queryOptions, useQuery } from "@tanstack/react-query"
import { toast } from "sonner"
import { api } from "@/api/endpoints"
import { alreadyGone } from "@/api/http"
import { useProgress } from "@/api/progress"
import { keys, queryClient, queueStatusQuery } from "@/api/queries"
import type { Job, JobNote, JobsQuery, QueueStatus } from "@/api/types"
import { errorText, type StatusTexts } from "@/features/errors/error-text"
import { i18n, t } from "@/i18n"
import { messageText } from "@/ui/messages"

export type HistoryFilter = "all" | "completed" | "failed" | "stopped"
export type QueuedRef = { id: string; priority: number }
export type MovePlan = { id: string; order: string[]; priority: number | null; after: string | null; before: string | null }

export const HISTORY_STATUSES: Record<HistoryFilter, string> = {
  all: "completed,failed,cancelled,interrupted",
  completed: "completed",
  failed: "failed",
  stopped: "cancelled,interrupted",
}

const queueKeys = {
  sources: ["queue", "import-sources"] as const,
  history: (query: JobsQuery) => [...keys.jobs, "history", query] as const,
}

export const historyQuery = (query: JobsQuery) =>
  infiniteQueryOptions({
    queryKey: queueKeys.history(query),
    queryFn: ({ pageParam, signal }) => api.jobs.list({ ...query, limit: 50, ...(pageParam ? { cursor: pageParam } : {}) }, signal),
    initialPageParam: null as string | null,
    getNextPageParam: (page) => page.next_cursor ?? undefined,
    staleTime: 5_000,
  })

export const importSourcesQuery = () => queryOptions({ queryKey: queueKeys.sources, queryFn: ({ signal }) => api.queue.importSources(signal), staleTime: 60_000 })

export function useQueueStatus(enabled = true): QueueStatus | undefined {
  const status = useQuery({ ...queueStatusQuery, enabled })
  return enabled ? status.data : undefined
}

export const useQueuedCount = (enabled = true): number => useQueueStatus(enabled)?.size ?? 0

export function refreshQueue() {
  void queryClient.invalidateQueries({ queryKey: keys.jobs })
  void queryClient.invalidateQueries({ queryKey: keys.queueItems })
  void queryClient.invalidateQueries({ queryKey: keys.queueStatus })
}

const notReplayable = () => ({ 409: t("This job has arguments that do not map to the current parameters; open it in its form to queue it again.") })

export async function act<T>(run: () => Promise<T>, failure: string, success?: string, texts?: StatusTexts): Promise<T | undefined> {
  try {
    const result = await run()
    if (success) toast.success(success)
    return result
  } catch (error) {
    toast.error(failure, { description: errorText(error, { 404: t("The job was removed meanwhile."), 409: t("The job changed meanwhile (it started or finished)."), ...texts }) })
    return undefined
  } finally {
    refreshQueue()
  }
}

export const requeue = (job: Job) =>
  act(async () => {
    const { job_id } = await api.jobs.retry(job.id)
    useProgress.getState().track(job_id, job.tab)
  }, t("Could not queue the job again"), t("Queued again"), notReplayable())

export const duplicate = (job: Job) => act(() => api.jobs.duplicate(job.id), t("Could not duplicate the job"), t("Duplicated"), notReplayable())
export const removeJob = (job: Job) => act(() => api.jobs.remove(job.id).catch(alreadyGone), job.status === "queued" ? t("Could not cancel the job") : t("Could not remove the job"))
export const setPriority = (job: Job, priority: number) => act(() => api.jobs.update(job.id, { priority }), t("Could not change the priority"))

export function starJob(job: Job, starred: boolean) {
  queryClient.setQueriesData<{ pages: { items: Job[] }[]; pageParams: unknown[] }>({ queryKey: [...keys.jobs, "history"] }, (data) =>
    data ? { ...data, pages: data.pages.map((p) => ({ ...p, items: p.items.map((i) => (i.id === job.id ? { ...i, starred } : i)) })) } : data,
  )
  return act(() => api.jobs.star([job.id], starred), t("Could not update the star"))
}

export function durationOf(job: Pick<Job, "started_at" | "finished_at">): number | null {
  if (!job.started_at || !job.finished_at) return null
  const ms = Date.parse(job.finished_at) - Date.parse(job.started_at)
  return Number.isFinite(ms) && ms >= 0 ? ms / 1000 : null
}

export function formatDuration(seconds: number, lng = i18n.language): string {
  const tenths = Math.round(seconds * 10) / 10
  if (tenths < 10) return t("{{seconds}} s", { seconds: tenths.toFixed(1), lng })
  const whole = Math.round(seconds)
  if (whole < 60) return t("{{seconds}} s", { seconds: whole, lng })
  const minutes = Math.floor(whole / 60)
  if (minutes < 60) return t("{{minutes}} min {{seconds}} s", { minutes, seconds: String(whole % 60).padStart(2, "0"), lng })
  return t("{{hours}} h {{minutes}} min", { hours: Math.floor(minutes / 60), minutes: String(minutes % 60).padStart(2, "0"), lng })
}

export const formLabel = (tab: string, lng = i18n.language): string =>
  tab === "img2img" ? t("img2img", { lng }) : tab === "extras" ? t("Extras", { lng }) : t("txt2img", { lng })

export function jobTitle(job: Pick<Job, "name" | "summary" | "tab">, lng = i18n.language): string {
  if (job.name) return job.name
  if (job.summary && job.summary !== job.tab) return job.summary
  return job.summary ? formLabel(job.tab, lng) : t("Untitled job", { lng })
}

export function noteText(note: JobNote | string, language = i18n.language): string {
  if (typeof note === "string") return t(note, { lng: language })
  const values = note.values ?? {}
  if (note.message === "{{note}}" && typeof values.note === "string") return messageText(i18n, values.note, language)
  const list = new Intl.ListFormat(language, { type: "conjunction" })
  const filled = Object.fromEntries(
    Object.entries(values).map(([k, v]) => [k, Array.isArray(v) ? list.format(v.map((item) => messageText(i18n, item, language))) : v]),
  )
  return t(note.message, { ...filled, lng: language })
}

export function moveIndex<T>(list: readonly T[], from: number, to: number): T[] {
  const next = [...list]
  if (from < 0 || from >= next.length) return next
  const [item] = next.splice(from, 1)
  next.splice(Math.max(0, Math.min(to, next.length)), 0, item as T)
  return next
}

export function planMove(jobs: readonly QueuedRef[], from: number, to: number): MovePlan | null {
  if (from === to || from < 0 || from >= jobs.length) return null
  const moved = moveIndex(jobs, from, to)
  const index = moved.findIndex((j) => j.id === jobs[from]!.id)
  const job = moved[index]!
  const above = moved[index - 1]
  const below = moved[index + 1]
  let priority = job.priority
  if (above?.priority !== priority && below?.priority !== priority) priority = above?.priority ?? below?.priority ?? priority
  return {
    id: job.id,
    order: moved.map((i) => i.id),
    priority: priority === job.priority ? null : priority,
    after: above?.priority === priority ? above.id : null,
    before: below?.priority === priority ? below.id : null,
  }
}

export function dropTarget(latest: readonly QueuedRef[], arranged: readonly QueuedRef[], id: string): { from: number; to: number } | null {
  const from = latest.findIndex((j) => j.id === id)
  if (from === -1) return null
  const rest = latest.filter((j) => j.id !== id)
  const queued = new Set(rest.map((j) => j.id))
  for (let i = arranged.findIndex((j) => j.id === id) - 1; i >= 0; i--) {
    const anchor = arranged[i]!.id
    if (queued.has(anchor)) return { from, to: rest.findIndex((j) => j.id === anchor) + 1 }
  }
  return { from, to: 0 }
}

export const PRIORITIES = [
  { value: 10, label: "High" },
  { value: 0, label: "Normal" },
  { value: -10, label: "Low" },
] as const

export function priorityLabel(priority: number): string | null {
  if (priority === 0) return null
  return PRIORITIES.find((p) => p.value === priority)?.label ?? (priority > 0 ? "High" : "Low")
}
