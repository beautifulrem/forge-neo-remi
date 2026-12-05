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
import { useProgress } from "@/api/progress"
import { keys, queryClient } from "@/api/queries"
import type { Job } from "@/api/types"
import { onWsEvent, useWs, type WsStatus } from "@/api/ws"
import { useSession } from "@/features/gallery/session-store"
import { sessionIsOwn } from "@/lib/tab-identity"
import { dispatchRun, forgetStoredRun, GENERATE_FORMS, type GenerateTab, hasActiveRuns, type PersistedRun, persistedRun, useRuns } from "./run-controller"
import type { JobOutcome } from "./run-machine"
import { loopRunsElsewhere } from "./loop-owner"

export const POLL_INTERVAL_MS = 2_000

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
function reconcile(tab: GenerateTab, jobId: string, job: Job | null) {
  const run = useRuns.getState().runs[tab]
  if (!run.jobs.includes(jobId)) return
  // A vanished job counts as failed: it ends forever / repeats instead of looping on nothing.
  const outcome = job ? outcomeOf(job.status, run.interrupting) : "failed"
  if (!outcome) {
    if (job?.status === "running") {
      if (run.running !== jobId) dispatchRun(tab, { type: "started", jobId })
      if (job.progress) {
        const progress = useProgress.getState()
        if (progress.running?.jobId !== jobId) {
          progress.started({ job_id: jobId, seq: job.seq, steps: job.progress.steps, job_count: job.progress.job_count })
        }
        useProgress.getState().progress({
          job_id: jobId,
          seq: job.seq,
          step: job.progress.step,
          steps: job.progress.steps,
          eta: job.progress.eta,
          job_no: job.progress.job_no,
          job_count: job.progress.job_count,
          text: job.progress.text ?? undefined,
        })
      }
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

/** Job ids being looked up (a reconnect and a queue change can ask at once). */
const checking = new Set<string>()

async function check(tab: GenerateTab, jobId: string) {
  if (checking.has(jobId)) return
  checking.add(jobId)
  try {
    let job: Job | null
    try {
      job = await api.jobs.get(jobId)
    } catch (error) {
      // Gone (404); any other failure (server restarting) is retried on the next hello.
      if (!(error instanceof ApiError && error.status === 404)) return
      job = null
    }
    reconcile(tab, jobId, job)
  } finally {
    checking.delete(jobId)
  }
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
 * one a form believes runs, and polls over HTTP while the WebSocket is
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
        if (run.running && run.running !== running) void resyncRuns([tab])
        if (running && run.jobs.includes(running) && run.running !== running) dispatchRun(tab, { type: "started", jobId: running })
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
  restoring = null
  checking.clear()
  stopPolling()
  polling = false
  for (const off of cleanups) off()
  cleanups = []
  wired = false
}
