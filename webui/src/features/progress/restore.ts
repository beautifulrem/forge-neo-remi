/**
 * Keeps the run controllers in step with the server where WebSocket events
 * can be missed: after a reload (`restoreRuns` re-attaches the jobs the
 * previous page load left in flight, unless this tab is a copy of one still
 * open: `sessionIsOwn`) and after a reconnect or a queue change
 * that contradicts the local state (`wireRunSync`). Each job of a form is
 * looked up with `GET /jobs/{id}`; what finished meanwhile is settled and its
 * results filed into the session.
 *
 * Jobs are attached to their form *before* they are looked up, so events
 * that arrive while a lookup is pending apply directly; a lookup answer for a
 * job those events already settled is ignored.
 */
import { api } from "@/api/endpoints"
import { ApiError } from "@/api/http"
import { hydrateRunningJob, type RunningJob, useProgress } from "@/api/progress"
import { keys, queryClient } from "@/api/queries"
import type { Job } from "@/api/types"
import { onWsEvent, useWs, type WsStatus } from "@/api/ws"
import { useSession } from "@/features/gallery/session-store"
import { sessionIsOwn } from "@/lib/tab-identity"
import { dispatchRun, forgetStoredRun, GENERATE_FORMS, type GenerateTab, hasActiveRuns, type PersistedRun, persistedRun, useRuns } from "./run-controller"
import type { JobOutcome } from "./run-machine"
import { loopRunsElsewhere } from "./loop-owner"

export const POLL_INTERVAL_MS = 2_000
/** Maximum number of concurrent `GET /jobs/{id}` resync lookups across active forms. */
export const MAX_CONCURRENT_CHECKS = 4

let restoring: Promise<void> | null = null

/** Once per page load: re-attaches the persisted jobs (this tab's own), then checks them. */
export function restoreRuns(): Promise<void> {
  restoring ??= restore().catch(() => {})
  return restoring
}

async function restore() {
  // read before asking below: a job queued meanwhile rewrites the stored run
  const saved = new Map<GenerateTab, PersistedRun>()
  for (const tab of GENERATE_FORMS) {
    const run = persistedRun(tab)
    if (run.jobs.length > 0) saved.set(tab, run)
  }
  // A duplicated tab copied these runs with the session storage: they stay the original tab's.
  if (saved.size > 0 && !(await sessionIsOwn())) {
    for (const tab of saved.keys()) forgetStoredRun(tab)
    return
  }
  for (const [tab, run] of saved) {
    for (const id of run.jobs) useProgress.getState().track(id, tab)
    dispatchRun(tab, { type: "restore", jobs: run.jobs, running: null })
  }
  await resyncRuns()
  // "Generate forever" / "Generate several times" go on after a reload while their job is still in flight.
  // A duplicated tab copied the loop with the session storage: the tab it came from still runs it.
  for (const [tab, run] of saved) {
    if (!(run.forever || run.repeatLeft > 0) || (await loopRunsElsewhere(tab, run.jobs))) continue
    dispatchRun(tab, { type: "resume", forever: run.forever, repeatLeft: run.repeatLeft })
  }
}

/** How a finished job counts for the run machine (null while it is queued or running). */
export function outcomeOf(status: Job["status"], interrupting: boolean): JobOutcome | null {
  switch (status) {
    case "queued":
    case "running":
      return null
    case "completed":
      return "completed"
    case "interrupted":
    case "cancelled":
      return "interrupted"
    case "failed":
      return interrupting ? "interrupted" : "failed"
  }
}

/** Applies the server's view of one job of `tab` (null: the server no longer knows it). */
function reconcile(tab: GenerateTab, jobId: string, job: Job | null, runningBefore: RunningJob | null) {
  const run = useRuns.getState().runs[tab]
  if (!run.jobs.includes(jobId)) return
  // A vanished job counts as failed: it ends forever / repeats instead of looping on nothing.
  const outcome = job ? outcomeOf(job.status, run.interrupting) : "failed"
  if (!outcome) {
    if (job?.status === "running") {
      if (run.running !== jobId) dispatchRun(tab, { type: "started", jobId })
      const runningNow = useProgress.getState().running
      // Do not overwrite live progress that arrived while the GET request was in flight.
      if (job.progress && (runningNow === null || runningNow === runningBefore)) hydrateRunningJob(job)
    }
    return
  }
  // The live progress of a job that has ended must not linger.
  if (useProgress.getState().running?.jobId === jobId) useProgress.getState().syncRunning(null)
  if (job && outcome !== "failed") {
    useSession.getState().addJob({ jobId, tab, outputs: job.outputs, infotext: job.infotext })
    useProgress.getState().completed({ job_id: jobId, seq: job.seq, outputs: job.outputs, infotext: job.infotext, status: job.status })
  } else if (job && outcome === "failed") {
    useProgress.getState().failed({ job_id: jobId, seq: job.seq, error: job.error ?? "Failed", status: job.status, errors: job.errors })
  }
  void queryClient.invalidateQueries({ queryKey: keys.jobs })
  void queryClient.invalidateQueries({ queryKey: keys.queueItems })
  if (job && outcome === "completed" && job.outputs.length > 0) {
    void queryClient.invalidateQueries({ queryKey: ["outputs"] })
  }
  dispatchRun(tab, { type: "finished", jobId, outcome })
}

type CheckEntry = {
  tab: GenerateTab
  promise: Promise<void>
  resolve: () => void
}

/** Jobs currently executing `GET /jobs/{id}`. */
const inFlight = new Map<string, Promise<void>>()
/** Jobs waiting for a concurrency slot (coalesced by jobId). */
const pendingChecks = new Map<string, CheckEntry>()
/** In-flight jobs invalidated again while their GET is pending (run one follow-up lookup). */
const recheck = new Map<string, GenerateTab>()
let restoreEpoch = 0

function drainChecks() {
  while (inFlight.size < MAX_CONCURRENT_CHECKS && pendingChecks.size > 0) {
    const next = pendingChecks.entries().next().value
    if (!next) break
    const [jobId, entry] = next
    pendingChecks.delete(jobId)
    inFlight.set(jobId, entry.promise)
    void runCheck(entry.tab, jobId, entry.resolve, restoreEpoch)
  }
}

async function runCheck(tab: GenerateTab, jobId: string, resolve: () => void, epoch: number) {
  try {
    let currentTab: GenerateTab | undefined = tab
    while (currentTab) {
      if (epoch !== restoreEpoch) return
      recheck.delete(jobId)
      if (!useRuns.getState().runs[currentTab].jobs.includes(jobId)) return
      const runningBefore = useProgress.getState().running
      let job: Job | null
      try {
        job = await api.jobs.get(jobId)
      } catch (error) {
        // A newer invalidation is still due even if this GET failed during a restart.
        if (!(error instanceof ApiError && error.status === 404)) {
          currentTab = recheck.get(jobId)
          continue
        }
        job = null
      }
      if (epoch !== restoreEpoch) return
      // A newer queue event may have switched the form to a different running job.
      if (job?.status !== "running" || !recheck.has(jobId)) reconcile(currentTab, jobId, job, runningBefore)
      currentTab = recheck.get(jobId)
    }
  } finally {
    if (epoch === restoreEpoch) {
      inFlight.delete(jobId)
      recheck.delete(jobId)
    }
    resolve()
    if (epoch === restoreEpoch) drainChecks()
  }
}

function check(tab: GenerateTab, jobId: string): Promise<void> {
  const queued = pendingChecks.get(jobId)
  if (queued) {
    queued.tab = tab
    return queued.promise
  }
  const active = inFlight.get(jobId)
  if (active) {
    recheck.set(jobId, tab)
    return active
  }
  let resolve!: () => void
  const promise = new Promise<void>((res) => {
    resolve = res
  })
  pendingChecks.set(jobId, { tab, promise, resolve })
  drainChecks()
  return promise
}

/** Looks up every job of `tabs` the run controllers wait for. */
export async function resyncRuns(tabs: readonly GenerateTab[] = GENERATE_FORMS): Promise<void> {
  const { runs } = useRuns.getState()
  await Promise.all(tabs.flatMap((tab) => runs[tab].jobs.map((jobId) => check(tab, jobId))))
}

let wired = false
let pollTimer: ReturnType<typeof setTimeout> | undefined
let polling = false
let socketEpoch = 0
let cleanups: (() => void)[] = []

function isWsUnhealthy(status: WsStatus): boolean {
  return status === "reconnecting" || status === "closed"
}

function stopPolling() {
  clearTimeout(pollTimer)
  pollTimer = undefined
}

function schedulePoll() {
  if (!wired || pollTimer !== undefined) return
  if (!hasActiveRuns() || !isWsUnhealthy(useWs.getState().status)) return
  pollTimer = setTimeout(() => {
    pollTimer = undefined
    void runPoll()
  }, POLL_INTERVAL_MS)
}

async function runPoll() {
  if (!wired || polling) return
  if (!hasActiveRuns() || !isWsUnhealthy(useWs.getState().status)) return
  polling = true
  const epoch = socketEpoch
  try {
    const [queue] = await Promise.all([api.queue.status().catch(() => null), resyncRuns()])
    // A live connection that opened during the poll may already have newer progress.
    if (queue && epoch === socketEpoch) {
      const runningId = useProgress.getState().running?.jobId
      const activeInForm = runningId !== undefined && GENERATE_FORMS.some((tab) => useRuns.getState().runs[tab].running === runningId)
      if (!activeInForm) useProgress.getState().syncRunning(queue.running ?? null)
    }
  } finally {
    polling = false
    schedulePoll()
  }
}

/**
 * Resyncs after every `hello` (a reconnect: events sent while the socket was
 * down are lost), when `queue.changed` names a running job other than the
 * one a form believes runs (and checks non-running tracked jobs on queue
 * changes), and polls over HTTP while the WebSocket is
 * unhealthy/disconnected during active runs.
 */
export function wireRunSync() {
  if (wired) return
  wired = true
  cleanups = [
    onWsEvent("hello", () => {
      stopPolling()
      void resyncRuns()
    }),
    onWsEvent("queue.changed", (e) => {
      if (e.running === undefined) return
      const running = e.running
      const { runs } = useRuns.getState()
      for (const tab of GENERATE_FORMS) {
        const run = runs[tab]
        // The job this form believes runs has ended without its event reaching us.
        const staleRunning = run.running !== null && run.running !== running
        if (running && run.jobs.includes(running) && run.running !== running) dispatchRun(tab, { type: "started", jobId: running })
        for (const jobId of run.jobs) {
          if (staleRunning || jobId !== running) void check(tab, jobId)
        }
      }
    }),
    useWs.subscribe((s, prev) => {
      if (s.status === prev.status) return
      if (isWsUnhealthy(s.status)) schedulePoll()
      else if (s.status === "open") {
        socketEpoch++
        stopPolling()
      }
    }),
    useRuns.subscribe(() => {
      if (hasActiveRuns()) schedulePoll()
      else stopPolling()
    }),
  ]
  schedulePoll()
}

/** Tests only. */
export function resetRestore() {
  restoreEpoch++
  restoring = null
  inFlight.clear()
  recheck.clear()
  for (const entry of pendingChecks.values()) entry.resolve()
  pendingChecks.clear()
  stopPolling()
  polling = false
  for (const off of cleanups) off()
  cleanups = []
  wired = false
}
