/**
 * Extras runs: submit the form as an `extras` job, follow it through the
 * progress store (its results arrive by WebSocket), interrupt it, and keep
 * this session's results with the source image each one came from (for the
 * before / after comparison).
 */
import { create } from "zustand"
import { persist } from "zustand/middleware"
import { api } from "@/api/endpoints"
import { ApiError, fieldMessages } from "@/api/http"
import { hydrateRunningJob, useProgress } from "@/api/progress"
import { keys, queryClient } from "@/api/queries"
import type { Job, JobOutput, TabSchema } from "@/api/types"
import { onWsEvent } from "@/api/ws"
import { runJobControl } from "@/features/progress/job-control"
import { submitTabJob } from "@/features/progress/submit-job"
import { t } from "@/i18n"
import type { RefusedValue } from "@/ui/schema"
import { bestEffortStorage, isRecord, isText, keepEntries, mergeTyped } from "@/lib/persist"
import { sessionIsOwn } from "@/lib/tab-identity"

export type ExtrasResult = {
  jobId: string
  outputs: JobOutput[]
  /** The single source image (upload / output id), when the run had one. */
  source: string | null
  info: string | null
  error?: string
  /** The values a failed run refused when it ran (shown translated). */
  errors?: RefusedValue[]
  at: number
}

type ExtrasRunState = {
  submitting: boolean
  interrupting: boolean
  /** Jobs this page queued that have not finished, oldest first. */
  jobs: string[]
  sources: Record<string, string | null>
  /** Finished runs, newest first. */
  results: ExtrasResult[]
  /** The result shown (job id); null = the newest. */
  selected: string | null
}

const KEEP = 30

export const useExtrasRuns = create<ExtrasRunState>()(
  persist(() => ({ submitting: false, interrupting: false, jobs: [], sources: {}, results: [], selected: null }) as ExtrasRunState, {
    name: "remi-extras-runs",
    version: 1,
    storage: bestEffortStorage(() => sessionStorage),
    partialize: ({ results, jobs, sources }) => ({ results, jobs, sources }),
    merge: (persisted, current) => {
      const merged = mergeTyped(persisted, current)
      return {
        ...merged,
        jobs: merged.jobs.filter((job) => typeof job === "string"),
        sources: keepEntries(merged.sources, (source): source is string | null => source === null || typeof source === "string"),
        results: merged.results.filter(isResult).map(({ errors, ...result }) => (errors === undefined ? result : { ...result, errors: fieldMessages(errors) })),
      }
    },
  }),
)

/** The jobs a previous page load left in flight (the session storage's, read as the store was made). */
const storedJobs = useExtrasRuns.getState().jobs

/** A stored run the page can show (sessionStorage edited by hand or written by another app). */
function isResult(value: unknown): value is ExtrasResult {
  return (
    isRecord(value) &&
    typeof value.jobId === "string" &&
    typeof value.at === "number" &&
    isText(value.source) &&
    isText(value.info) &&
    isText(value.error) &&
    (value.errors === undefined || Array.isArray(value.errors)) &&
    Array.isArray(value.outputs) &&
    value.outputs.every(isOutput)
  )
}

/** A size in pixels, or none stored. A function declaration: `persist` rehydrates inside `create()` above, before a const below it exists. */
function isPixels(value: unknown): boolean {
  return value === null || value === undefined || (typeof value === "number" && Number.isInteger(value) && value >= 0)
}

/** A stored output: every field the page renders or passes on is of its kind (an object as a React child crashed the page). */
function isOutput(value: unknown): value is JobOutput {
  return (
    isRecord(value) &&
    typeof value.id === "string" &&
    typeof value.kind === "string" &&
    isPixels(value.width) &&
    isPixels(value.height) &&
    isText(value.infotext) &&
    isText(value.role) &&
    (value.missing === null || value.missing === undefined || typeof value.missing === "boolean")
  )
}

/** The source image of the form when it processes one image ("Single Image"). */
export function singleSource(core: Record<string, unknown>): string | null {
  const mode = core.mode ?? "Single Image"
  return mode === "Single Image" && typeof core.image === "string" ? core.image : null
}

export async function runExtras(): Promise<void> {
  const schema = queryClient.getQueryData<TabSchema>(keys.schema("extras"))
  const state = useExtrasRuns.getState()
  if (!schema || state.submitting) return
  // submitting from the press: a second one while an upload lands queues nothing more
  useExtrasRuns.setState({ submitting: true })
  try {
    await submitTabJob("extras", schema, {
      onCreated: ({ body, jobIds }) => {
        const source = singleSource(body.core)
        useExtrasRuns.setState((s) => ({ jobs: [...s.jobs, ...jobIds], sources: { ...s.sources, ...Object.fromEntries(jobIds.map((id) => [id, source])) } }))
      },
    })
  } finally {
    useExtrasRuns.setState({ submitting: false })
  }
}

let interruptOp = 0
let activeInterrupt: { op: number; jobs: Set<string> } | null = null

function settleInterrupted(ids: Iterable<string>, op?: number): boolean {
  if (!activeInterrupt) return false
  if (op !== undefined && activeInterrupt.op !== op) return true
  for (const id of ids) activeInterrupt.jobs.delete(id)
  if (activeInterrupt.jobs.size === 0) {
    activeInterrupt = null
    return false
  }
  return true
}

function removeTrackedExtras(id: string, op?: number) {
  useExtrasRuns.setState((s) => {
    const remaining = s.jobs.filter((job) => job !== id)
    const sources = { ...s.sources }
    delete sources[id]
    const nextInterrupting = op !== undefined && activeInterrupt?.op === op ? settleInterrupted([id], op) : s.interrupting
    return { jobs: remaining, sources, interrupting: nextInterrupting }
  })
}

function finishExtrasFromJob(id: string, job: Job) {
  if (useProgress.getState().running?.jobId === id) useProgress.getState().syncRunning(null)
  const errors = job.status === "failed" ? fieldMessages(job.errors) : []
  finishExtras({
    jobId: id,
    outputs: job.outputs,
    infotext: job.infotext,
    error: job.status === "failed" ? (job.error ?? undefined) : undefined,
    ...(errors.length ? { errors } : {}),
  })
}

/** Interrupts the running Extras job and cancels the queued ones of this page. */
export function interruptExtras() {
  const { jobs, interrupting } = useExtrasRuns.getState()
  if (jobs.length === 0 || interrupting) return
  const running = useProgress.getState().running?.jobId
  const op = ++interruptOp
  activeInterrupt = { op, jobs: new Set(jobs) }
  useExtrasRuns.setState({ interrupting: true })
  let cancelReported = false
  const reportCancel = () => {
    if (cancelReported) return false
    cancelReported = true
    return true
  }
  let awaitingTerminal = false
  let failed = false
  const tasks = jobs.map(async (id) => {
    if (id === running) {
      let gone = false
      const ok = await runJobControl(
        async () => {
          let job: Job
          try {
            job = await api.jobs.interrupt(id)
          } catch (error) {
            if (error instanceof ApiError && error.status === 404) gone = true
            throw error
          }
          // A disconnected socket may have missed the terminal event before this request.
          if (job?.status && job.status !== "running" && job.status !== "queued") finishExtrasFromJob(id, job)
          else awaitingTerminal = true
        },
        t("Could not interrupt"),
      )
      if (!ok) failed = true
      else if (gone) {
        if (useProgress.getState().running?.jobId === id) useProgress.getState().syncRunning(null)
        removeTrackedExtras(id, op)
      }
    } else {
      let gone = false
      const ok = await runJobControl(
        () =>
          api.jobs.remove(id).catch((error: unknown) => {
            if (error instanceof ApiError && error.status === 404) gone = true
            throw error
          }),
        t("Could not cancel the job"),
        { shouldToast: reportCancel },
      )
      if (!ok) failed = true
      else if (gone) {
        if (useProgress.getState().running?.jobId === id) useProgress.getState().syncRunning(null)
        removeTrackedExtras(id, op)
      } else {
        // Already settled via WebSocket while DELETE was in flight.
        const current = useExtrasRuns.getState()
        if (!current.jobs.includes(id) && !(id in current.sources)) return
        // DELETE returns 204 both when a queued job was removed and when a running job was only
        // signalled to cancel. Confirm with GET before discarding the job and its source.
        try {
          const job = await api.jobs.get(id)
          if (job.status === "running" || job.status === "queued") {
            awaitingTerminal = true
          } else {
            finishExtrasFromJob(id, job)
          }
        } catch (error) {
          if (error instanceof ApiError && error.status === 404) {
            if (useProgress.getState().running?.jobId === id) useProgress.getState().syncRunning(null)
            removeTrackedExtras(id, op)
          } else {
            // Cannot confirm whether the server deleted or signalled the job: keep tracking it.
            failed = true
          }
        }
      }
    }
  })
  void Promise.all(tasks).then(() => {
    if ((failed || !awaitingTerminal) && activeInterrupt?.op === op) {
      activeInterrupt = null
      useExtrasRuns.setState({ interrupting: false })
    }
  })
}

/** Records a finished job of this page (from the progress store). */
export function finishExtras(result: { jobId: string; outputs: JobOutput[]; infotext?: string | null; error?: string; errors?: RefusedValue[] }) {
  useExtrasRuns.setState((s) => {
    if (!s.jobs.includes(result.jobId) && !(result.jobId in s.sources)) return s
    const finished: ExtrasResult = {
      jobId: result.jobId,
      outputs: result.outputs,
      source: s.sources[result.jobId] ?? null,
      info: result.infotext ?? null,
      error: result.error,
      ...(result.errors?.length ? { errors: result.errors } : {}),
      at: Date.now(),
    }
    const sources = { ...s.sources }
    delete sources[result.jobId]
    const jobs = s.jobs.filter((id) => id !== result.jobId)
    const interrupting = activeInterrupt ? settleInterrupted([result.jobId]) : jobs.length === 0 ? false : s.interrupting
    return {
      jobs,
      interrupting,
      sources,
      results: [finished, ...s.results.filter((item) => item.jobId !== result.jobId)].slice(0, KEEP),
      selected: null,
    }
  })
}

let wired = false

/** Feeds finished Extras jobs into the run store (once per app). */
export function wireExtrasRuns() {
  if (wired) return
  wired = true
  useProgress.subscribe((s, prev) => {
    const job = s.last.extras
    if (job && job !== prev.last.extras) finishExtras(job)
  })
  // Jobs still in flight when the page was reloaded: follow them again. A duplicated tab copied
  // them with the session storage: they stay the original tab's.
  if (storedJobs.length > 0) {
    void sessionIsOwn().then((own) => {
      if (!own) return forgetCopiedJobs()
      for (const id of storedJobs) useProgress.getState().track(id, "extras")
      void resyncExtras()
    })
  }
  // a reconnect: a job that ended while the socket was down sent its event to nobody
  onWsEvent("hello", () => void sessionIsOwn().then(() => resyncExtras()))
}

/**
 * In a duplicated tab: stops counting the jobs a previous page load left (its original's) as this
 * page's, without touching them on the server; jobs queued here since stay.
 */
export function forgetCopiedJobs() {
  useExtrasRuns.setState((s) => {
    const sources = { ...s.sources }
    for (const id of storedJobs) delete sources[id]
    const jobs = s.jobs.filter((id) => !storedJobs.includes(id))
    const interrupting = activeInterrupt ? settleInterrupted(storedJobs) : jobs.length === 0 ? false : s.interrupting
    return { jobs, interrupting, sources }
  })
}

/**
 * Asks the server about this page's jobs in flight: an ended one records its
 * result, one the server no longer knows (404) its error. Any other failure
 * (the server restarting) leaves the job followed until the next `hello`.
 */
export async function resyncExtras(): Promise<void> {
  await Promise.all(
    useExtrasRuns.getState().jobs.map(async (id) => {
      let job: Job
      try {
        job = await api.jobs.get(id)
      } catch (error) {
        // Raw catalog key: `jobErrorText` translates it in the current UI language at render time.
        if (error instanceof ApiError && error.status === 404) {
          if (useProgress.getState().running?.jobId === id) useProgress.getState().syncRunning(null)
          finishExtras({ jobId: id, outputs: [], error: "The job is gone" })
        }
        return
      }
      if (job.status === "queued") return
      if (job.status === "running") {
        hydrateRunningJob(job)
        return
      }
      finishExtrasFromJob(id, job)
    }),
  )
}

/** Tests: forget everything. */
export function resetExtrasRuns() {
  interruptOp = 0
  activeInterrupt = null
  useExtrasRuns.setState({ submitting: false, interrupting: false, jobs: [], sources: {}, results: [], selected: null })
}
