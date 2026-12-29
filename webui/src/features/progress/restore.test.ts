import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { api } from "@/api/endpoints"
import { ApiError } from "@/api/http"
import { useProgress } from "@/api/progress"
import { keys, queryClient } from "@/api/queries"
import type { JobDetail } from "@/api/types"
import { useWs } from "@/api/ws"
import { tabSchema } from "@/api/mock/fixtures"
import { useSession } from "@/features/gallery/session-store"
import { claimTabId, resetTabIdentity, TAB_CHANNEL, TAB_ID_KEY, type TabClaim } from "@/lib/tab-identity"
import { FakeSocket } from "@/test/fake-socket"
import { forgetCopiedRuns } from "./copied-runs"
import { loopRunsElsewhere } from "./loop-owner"
import { MAX_CONCURRENT_CHECKS, resetRestore, restoreRuns, resyncRuns, wireRunSync, POLL_INTERVAL_MS } from "./restore"
import { dispatchRun, MAX_RUNS, persistedJobs, persistedRun, persistKey, resetRunControllers, useRuns, wireRunControllers } from "./run-controller"
import { phaseOf } from "./run-machine"
import { created, jobDetail } from "@/test/api-fixtures"

const job = jobDetail

/** `GET /jobs/{id}` answering from `jobs` (404 for unknown ids). */
function serverJobs(jobs: Record<string, JobDetail>) {
  return vi.spyOn(api.jobs, "get").mockImplementation(async (id) => {
    const found = jobs[id]
    if (!found) throw new ApiError(404, "not found")
    return found
  })
}

async function socket() {
  useWs.getState().connect()
  await vi.waitFor(() => expect(FakeSocket.instances.length).toBeGreaterThan(0))
  const ws = FakeSocket.instances.at(-1)!
  ws.open()
  return ws
}

const send = (ws: FakeSocket, event: object) => ws.receive(JSON.stringify(event))

beforeEach(() => {
  FakeSocket.instances = []
  vi.stubGlobal("WebSocket", FakeSocket)
  resetRunControllers()
  resetRestore()
  wireRunControllers()
  wireRunSync()
  useSession.getState().clear()
  useProgress.setState({ running: null, owned: {}, last: {}, orphans: {} })
  queryClient.setQueryData(keys.schema("txt2img"), tabSchema("txt2img"))
})
afterEach(() => {
  useWs.getState().disconnect()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe("restoreRuns", () => {
  it("re-attaches queued/running jobs and files finished ones", async () => {
    // A previous page load left three jobs in flight.
    dispatchRun("txt2img", { type: "submitted", jobIds: ["a", "b", "c"] })
    expect(persistedJobs("txt2img")).toEqual(["a", "b", "c"])
    resetRunControllers()
    sessionStorage.setItem(persistKey("txt2img"), JSON.stringify(["a", "b", "c"]))

    const get = serverJobs({
      a: job("a", "completed", [{ id: "out-a", kind: "image", infotext: "a\nSteps: 1, Seed: 1, Size: 8x8" }]),
      b: job("b", "running"),
      c: job("c", "queued"),
    })
    await restoreRuns()
    // Each persisted id is looked up on its own (no history page to fall off).
    expect(get.mock.calls.map(([id]) => id).sort()).toEqual(["a", "b", "c"])
    expect(useRuns.getState().runs.txt2img).toMatchObject({ jobs: ["b", "c"], running: "b" })
    expect(useProgress.getState().owned).toMatchObject({ b: "txt2img", c: "txt2img" })
    expect(useSession.getState().items.map((item) => item.fileId)).toEqual(["out-a"])
    expect(persistedJobs("txt2img")).toEqual(["b", "c"])
  })

  it("keeps Generate forever going across a reload while its job is in flight", async () => {
    // A previous page load was generating forever: its job is still running.
    vi.spyOn(api.jobs, "create").mockResolvedValue(created("f1"))
    dispatchRun("txt2img", { type: "forever", on: true })
    await vi.waitFor(() => expect(persistedRun("txt2img")).toEqual({ jobs: ["f1"], forever: true, repeatLeft: 0 }))
    resetRunControllers()
    sessionStorage.setItem(persistKey("txt2img"), JSON.stringify({ jobs: ["f1"], forever: true, repeatLeft: 0 }))

    const ws = await socket()
    serverJobs({ f1: job("f1", "running") })
    await restoreRuns()
    // The menu's "Generate forever" is checked again, and the run after this one is queued.
    expect(useRuns.getState().runs.txt2img).toMatchObject({ jobs: ["f1"], running: "f1", forever: true })
    expect(persistedRun("txt2img").forever).toBe(true)
    const create = vi.spyOn(api.jobs, "create").mockResolvedValue(created("f2"))
    send(ws, { type: "job.completed", job_id: "f1", seq: 1, status: "completed", outputs: [] })
    await vi.waitFor(() => expect(create).toHaveBeenCalledTimes(1))
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["f2"]))
  })

  it("leaves a loop another tab is running to that tab", async () => {
    // This tab is generating forever: its job is in flight.
    vi.spyOn(api.jobs, "create").mockResolvedValue(created("f1"))
    dispatchRun("txt2img", { type: "forever", on: true })
    await vi.waitFor(() => expect(persistedRun("txt2img")).toEqual({ jobs: ["f1"], forever: true, repeatLeft: 0 }))
    // A second tab opens: nothing in memory, its own session storage is empty, local storage is shared.
    resetRunControllers()
    useProgress.setState({ running: null, owned: {}, last: {}, orphans: {} })
    sessionStorage.clear()
    const ws = await socket()
    serverJobs({ f1: job("f1", "running") })
    await restoreRuns()
    expect(useRuns.getState().runs.txt2img).toMatchObject({ jobs: [], forever: false })
    // The loop's next job is queued by its own tab only, not once more by this one.
    // (the spy of this tab's first submit, counted from here)
    const create = vi.spyOn(api.jobs, "create").mockResolvedValue(created("f2"))
    create.mockClear()
    send(ws, { type: "job.completed", job_id: "f1", seq: 1, status: "completed", outputs: [] })
    await new Promise((resolve) => setTimeout(resolve, 50))
    expect(create).not.toHaveBeenCalled()
  })

  it("leaves a loop to the tab it was duplicated from, which still runs it", async () => {
    // A duplicated tab starts with a copy of the original's session storage: the loop's job in flight.
    sessionStorage.setItem(persistKey("txt2img"), JSON.stringify({ jobs: ["f1"], forever: true, repeatLeft: 0 }))
    // The original tab is alive and still looping txt2img.
    const original = new BroadcastChannel("remi-run-loops")
    original.onmessage = (event: MessageEvent<{ type: string; tab: string; id: string; jobs: string[] }>) => {
      if (event.data.type === "who-loops" && event.data.tab === "txt2img" && event.data.jobs.includes("f1")) original.postMessage({ type: "loops", tab: "txt2img", id: event.data.id })
    }
    try {
      const ws = await socket()
      serverJobs({ f1: job("f1", "running") })
      await restoreRuns()
      expect(useRuns.getState().runs.txt2img).toMatchObject({ forever: false, repeatLeft: 0 })
      const create = vi.spyOn(api.jobs, "create").mockResolvedValue(created("f2"))
      send(ws, { type: "job.completed", job_id: "f1", seq: 1, status: "completed", outputs: [] })
      await new Promise((resolve) => setTimeout(resolve, 50))
      expect(create).not.toHaveBeenCalled()
    } finally {
      original.close()
    }
  })

  it("answers a duplicated tab that asks who loops a form", async () => {
    vi.spyOn(api.jobs, "create").mockResolvedValue(created("f1"))
    dispatchRun("txt2img", { type: "forever", on: true })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img).toMatchObject({ forever: true, jobs: ["f1"] }))
    const asker = new BroadcastChannel("remi-run-loops")
    try {
      const answer = new Promise<unknown>((resolve) => {
        asker.onmessage = (event: MessageEvent) => resolve(event.data)
      })
      // another tab's own loop of the same form (other jobs) gets no answer
      asker.postMessage({ type: "who-loops", tab: "txt2img", id: "q0", jobs: ["elsewhere"] })
      asker.postMessage({ type: "who-loops", tab: "txt2img", id: "q1", jobs: ["f1"] })
      expect(await answer).toEqual({ type: "loops", tab: "txt2img", id: "q1" })
    } finally {
      asker.close()
    }
  })

  // A tab duplicated just as the loop moved on asked about the job its storage copy named, which
  // the loop had finished a moment before: no tab answered, and both tabs ran the loop.
  it("answers for a job its loop has just finished", async () => {
    vi.spyOn(api.jobs, "create").mockResolvedValue(created("f1"))
    const ws = await socket()
    dispatchRun("txt2img", { type: "forever", on: true })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img).toMatchObject({ forever: true, jobs: ["f1"] }))
    vi.spyOn(api.jobs, "create").mockResolvedValue(created("f2"))
    send(ws, { type: "job.completed", job_id: "f1", seq: 1, status: "completed", outputs: [] })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["f2"]))
    expect(await loopRunsElsewhere("txt2img", ["f1"])).toBe(true)
    // a job this tab never ran is still not its loop
    expect(await loopRunsElsewhere("txt2img", ["elsewhere"])).toBe(false)
  })

  it("does not start Generate forever again when its job ended while the page was closed", async () => {
    sessionStorage.setItem(persistKey("txt2img"), JSON.stringify({ jobs: ["f1"], forever: true, repeatLeft: 0 }))
    serverJobs({ f1: job("f1", "completed") })
    const create = vi.spyOn(api.jobs, "create")
    await restoreRuns()
    expect(create).not.toHaveBeenCalled()
    expect(useRuns.getState().runs.txt2img).toMatchObject({ jobs: [], forever: false })
    expect(sessionStorage.getItem(persistKey("txt2img"))).toBeNull()
  })

  it("reads the bare job list an older version persisted", () => {
    sessionStorage.setItem(persistKey("img2img"), JSON.stringify(["x", 3, "y"]))
    expect(persistedRun("img2img")).toEqual({ jobs: ["x", "y"], forever: false, repeatLeft: 0 })
  })

  it("forgets jobs the server no longer knows", async () => {
    sessionStorage.setItem(persistKey("img2img"), JSON.stringify(["gone"]))
    serverJobs({})
    await restoreRuns()
    expect(sessionStorage.getItem(persistKey("img2img"))).toBeNull()
    expect(useRuns.getState().runs.img2img.jobs).toEqual([])
  })

  it("applies a job event that arrives while its lookup is pending", async () => {
    const ws = await socket()
    sessionStorage.setItem(persistKey("txt2img"), JSON.stringify(["r"]))
    let answer!: (value: JobDetail) => void
    const get = vi.spyOn(api.jobs, "get").mockReturnValue(new Promise((resolve) => (answer = resolve)))
    const restored = restoreRuns()
    // (the jobs are attached once the tab knows they are its own, then looked up)
    await vi.waitFor(() => expect(get).toHaveBeenCalled())
    // The job finishes before the (stale) lookup answer arrives.
    send(ws, { type: "job.completed", job_id: "r", seq: 1, status: "completed", outputs: [] })
    answer(job("r", "running"))
    await restored
    expect(phaseOf(useRuns.getState().runs.txt2img)).toBe("idle")
    expect(sessionStorage.getItem(persistKey("txt2img"))).toBeNull()
  })

  it("does not drop a job submitted while the restore is pending", async () => {
    sessionStorage.setItem(persistKey("txt2img"), JSON.stringify(["old"]))
    let answer!: (value: JobDetail) => void
    const lookup = new Promise<JobDetail>((resolve) => (answer = resolve))
    // (a job queued before the restored ones are attached is looked up with them)
    vi.spyOn(api.jobs, "get").mockImplementation((id) => (id === "old" ? lookup : Promise.resolve(job(id, "queued"))))
    const restored = restoreRuns()
    dispatchRun("txt2img", { type: "submitted", jobIds: ["new"] })
    answer(job("old", "completed"))
    await restored
    expect(useRuns.getState().runs.txt2img.jobs).toEqual(["new"])
    expect(persistedJobs("txt2img")).toEqual(["new"])
  })
})

describe("runs a duplicated tab copied", () => {
  let original: TabClaim | null = null
  afterEach(() => {
    original?.close()
    original = null
    resetTabIdentity()
  })

  /**
   * This page load starts as the tab `id` (its session storage says so). An answer comes at once,
   * so a tab that expects one waits long; one that expects none waits briefly.
   */
  function startAs(id: string, { answered = false } = {}) {
    sessionStorage.setItem(TAB_ID_KEY, id)
    resetTabIdentity({ wait: answered ? 5000 : 30 })
  }

  /** The tab `id` is open in another browser tab. */
  async function openElsewhere(id: string) {
    const storage = new Map([[TAB_ID_KEY, id]])
    original = claimTabId({ storage: { getItem: (key) => storage.get(key) ?? null, setItem: (key, value) => void storage.set(key, value) }, channel: new BroadcastChannel(TAB_CHANNEL), wait: 10 })
    expect(await original.owned).toBe(true)
  }

  // no other tab has its id: its own question must not come back as another tab's answer
  it("are restored by a reload of the same tab", async () => {
    startAs("restore-reloaded")
    sessionStorage.setItem(persistKey("txt2img"), JSON.stringify({ jobs: ["r1"], forever: false, repeatLeft: 0 }))
    serverJobs({ r1: job("r1", "running") })
    await restoreRuns()
    expect(useRuns.getState().runs.txt2img).toMatchObject({ jobs: ["r1"], running: "r1" })
    expect(useProgress.getState().owned).toMatchObject({ r1: "txt2img" })
    expect(sessionStorage.getItem(TAB_ID_KEY)).toBe("restore-reloaded")
  })

  // Duplicating a tab copies its session storage: both tabs followed the same jobs, filed their
  // results and ran the loop.
  it("are left to the open tab it was duplicated from", async () => {
    await openElsewhere("restore-duplicated")
    startAs("restore-duplicated", { answered: true })
    sessionStorage.setItem(persistKey("txt2img"), JSON.stringify({ jobs: ["d1"], forever: true, repeatLeft: 0 }))
    sessionStorage.setItem(persistKey("img2img"), JSON.stringify({ jobs: ["d2"], forever: false, repeatLeft: 0 }))
    const ws = await socket()
    const get = serverJobs({ d1: job("d1", "running"), d2: job("d2", "queued") })
    const restored = restoreRuns()
    // a job the copy queues while it asks is its own
    dispatchRun("img2img", { type: "submitted", jobIds: ["own"] })
    await restored
    expect(get).not.toHaveBeenCalled()
    expect(useProgress.getState().owned).toEqual({})
    expect(useRuns.getState().runs.txt2img).toMatchObject({ jobs: [], forever: false })
    expect(useRuns.getState().runs.img2img.jobs).toEqual(["own"])
    expect(sessionStorage.getItem(persistKey("txt2img"))).toBeNull()
    expect(persistedJobs("img2img")).toEqual(["own"])
    // it is a tab of its own from now on: its next reload restores its own runs
    expect(sessionStorage.getItem(TAB_ID_KEY)).not.toBe("restore-duplicated")
    // the original's loop goes on in the original only
    const create = vi.spyOn(api.jobs, "create").mockResolvedValue(created("next"))
    send(ws, { type: "job.completed", job_id: "d1", seq: 1, status: "completed", outputs: [] })
    await new Promise((resolve) => setTimeout(resolve, 50))
    expect(create).not.toHaveBeenCalled()
  })

  // The copy took a new id at boot but dropped the runs only when a generate page restored them:
  // a copy showing the queue kept them, and its next reload (under its new id) took them.
  it("are dropped at boot by a copy that shows no generate page", async () => {
    await openElsewhere("restore-copied-elsewhere")
    startAs("restore-copied-elsewhere", { answered: true })
    sessionStorage.setItem(persistKey("txt2img"), JSON.stringify({ jobs: ["c1"], forever: true, repeatLeft: 0 }))
    // the copy's first page load: the boot (main.tsx), no generate page
    await forgetCopiedRuns()
    expect(sessionStorage.getItem(persistKey("txt2img"))).toBeNull()
    // its next reload, the original still open
    resetTabIdentity({ wait: 30 })
    resetRestore()
    const get = serverJobs({ c1: job("c1", "running") })
    await restoreRuns()
    expect(get).not.toHaveBeenCalled()
    expect(useProgress.getState().owned).toEqual({})
    expect(useRuns.getState().runs.txt2img).toMatchObject({ jobs: [], forever: false })
  })

  it("are kept at boot by a reload of the same tab", async () => {
    startAs("restore-kept-at-boot")
    sessionStorage.setItem(persistKey("txt2img"), JSON.stringify({ jobs: ["k1"], forever: false, repeatLeft: 0 }))
    await forgetCopiedRuns()
    expect(persistedJobs("txt2img")).toEqual(["k1"])
  })
})

describe("resync after missed events", () => {
  it("goes idle when the job completed while the socket was down", async () => {
    let ws = await socket()
    vi.spyOn(api.jobs, "create").mockResolvedValue(created("j1"))
    dispatchRun("txt2img", { type: "forever", on: true })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1"]))
    send(ws, { type: "job.started", job_id: "j1", seq: 1 })
    useProgress.getState().progress({ job_id: "j1", seq: 1, step: 3, steps: 8 })

    // Laptop sleeps: the socket drops and the job fails meanwhile (so forever stops).
    ws.drop()
    serverJobs({ j1: job("j1", "failed") })
    ws = await socket()
    send(ws, { type: "hello", features: [] })
    send(ws, { type: "queue.changed", size: 0, paused: false, running: null })

    await vi.waitFor(() => expect(phaseOf(useRuns.getState().runs.txt2img)).toBe("idle"))
    expect(useRuns.getState().runs.txt2img.forever).toBe(false)
    expect(useProgress.getState().running).toBeNull()
    expect(sessionStorage.getItem(persistKey("txt2img"))).toBeNull()
  })

  it("files the results of a job that completed unseen and keeps generating forever", async () => {
    const ws = await socket()
    const create = vi.spyOn(api.jobs, "create").mockResolvedValueOnce(created("f1")).mockResolvedValueOnce(created("f2"))
    dispatchRun("txt2img", { type: "forever", on: true })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["f1"]))
    send(ws, { type: "job.started", job_id: "f1", seq: 1 })
    serverJobs({ f1: job("f1", "completed", [{ id: "out-f1", kind: "image" }]) })
    // A queue change naming another running job reveals the missed completion.
    send(ws, { type: "queue.changed", size: 0, running: "someone-else" })
    await vi.waitFor(() => expect(create).toHaveBeenCalledTimes(2))
    expect(useSession.getState().items.map((item) => item.fileId)).toEqual(["out-f1"])
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["f2"]))
  })

  it("marks a queued job running when the queue says it runs", async () => {
    const ws = await socket()
    dispatchRun("img2img", { type: "submitted", jobIds: ["q1"] })
    send(ws, { type: "queue.changed", size: 0, running: "q1" })
    expect(phaseOf(useRuns.getState().runs.img2img)).toBe("running")
  })

  it("prunes a deleted queued job on queue.changed and returns to idle when the running job finishes", async () => {
    const ws = await socket()
    dispatchRun("txt2img", { type: "submitted", jobIds: ["job-1", "job-2"] })
    send(ws, { type: "job.started", job_id: "job-1", seq: 1 })
    expect(useRuns.getState().runs.txt2img).toMatchObject({ jobs: ["job-1", "job-2"], running: "job-1" })
    expect(persistedJobs("txt2img")).toEqual(["job-1", "job-2"])

    // job-2 was cancelled from /queue: server returns 404 for job-2 and broadcasts queue.changed.
    const get = serverJobs({ "job-1": job("job-1", "running") })
    send(ws, { type: "queue.changed", size: 0, paused: false, running: "job-1" })

    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["job-1"]))
    expect(get).toHaveBeenCalledWith("job-2")
    expect(get).not.toHaveBeenCalledWith("job-1")
    expect(persistedJobs("txt2img")).toEqual(["job-1"])

    send(ws, { type: "job.completed", job_id: "job-1", seq: 1, status: "completed", outputs: [] })
    expect(phaseOf(useRuns.getState().runs.txt2img)).toBe("idle")
    expect(sessionStorage.getItem(persistKey("txt2img"))).toBeNull()
  })

  it("runs a follow-up lookup when a queued job is deleted while an earlier GET is still pending (no reconnect)", async () => {
    const ws = await socket()
    dispatchRun("txt2img", { type: "submitted", jobIds: ["job-1", "job-2"] })
    send(ws, { type: "job.started", job_id: "job-1", seq: 1 })

    let resolveFirst!: (value: JobDetail) => void
    let resolveSecond!: (value: JobDetail) => void
    let rejectSecond!: (error: unknown) => void
    const get = vi
      .spyOn(api.jobs, "get")
      .mockImplementationOnce(() => new Promise<JobDetail>((resolve) => (resolveFirst = resolve)))
      .mockImplementationOnce(
        () =>
          new Promise<JobDetail>((resolve, reject) => {
            resolveSecond = resolve
            rejectSecond = reject
          }),
      )

    // First queue event starts GET #1 for job-2 while job-1 is running.
    send(ws, { type: "queue.changed", size: 1, paused: false, running: "job-1" })
    expect(get).toHaveBeenCalledTimes(1)
    expect(get).toHaveBeenCalledWith("job-2")

    // While GET #1 is held, job-2 is deleted and the final queue.changed arrives (no reconnect).
    send(ws, { type: "queue.changed", size: 0, paused: false, running: "job-1" })
    // Single-flight guard keeps only one GET in flight for job-2.
    expect(get).toHaveBeenCalledTimes(1)

    // GET #1 returns stale "queued"; follow-up GET #2 must start automatically.
    resolveFirst(job("job-2", "queued"))
    await vi.waitFor(() => expect(get).toHaveBeenCalledTimes(2))
    expect(get).toHaveBeenLastCalledWith("job-2")

    // GET #2 reports 404, pruning job-2 from run.jobs and sessionStorage.
    void resolveSecond
    rejectSecond(new ApiError(404, "not found"))
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["job-1"]))
    expect(persistedJobs("txt2img")).toEqual(["job-1"])

    send(ws, { type: "job.completed", job_id: "job-1", seq: 1, status: "completed", outputs: [] })
    expect(phaseOf(useRuns.getState().runs.txt2img)).toBe("idle")
    expect(sessionStorage.getItem(persistKey("txt2img"))).toBeNull()
  })

  it("waits for the follow-up lookup even when the first request fails transiently", async () => {
    dispatchRun("txt2img", { type: "submitted", jobIds: ["pending"] })
    let reject!: (error: unknown) => void
    const get = vi.spyOn(api.jobs, "get")
      .mockReturnValueOnce(new Promise<JobDetail>((_, fail) => (reject = fail)))
      .mockRejectedValueOnce(new ApiError(404, "gone"))
    const first = resyncRuns()
    const again = resyncRuns()
    reject(new ApiError(503, "temporarily unavailable"))
    await again
    expect(get).toHaveBeenCalledTimes(2)
    expect(persistedJobs("txt2img")).toEqual([])
    await first
  })

  it("does not roll the active form back to a job superseded during its lookup", async () => {
    const ws = await socket()
    dispatchRun("txt2img", { type: "submitted", jobIds: ["old", "new"] })
    let resolve!: (value: JobDetail) => void
    let previous!: (value: JobDetail) => void
    const get = vi.spyOn(api.jobs, "get")
      .mockReturnValueOnce(new Promise<JobDetail>((done) => (resolve = done)))
      .mockReturnValueOnce(new Promise<JobDetail>((done) => (previous = done)))
    send(ws, { type: "queue.changed", size: 1, running: "new" })
    send(ws, { type: "queue.changed", size: 0, running: "new" })
    resolve(job("old", "running"))
    await vi.waitFor(() => expect(get).toHaveBeenCalledTimes(2))
    expect(useRuns.getState().runs.txt2img.running).toBe("new")
    previous(job("old", "completed"))
    await vi.waitFor(() => expect(persistedJobs("txt2img")).toEqual(["new"]))
  })

  it("does not let a delayed running snapshot overwrite newer live progress (no reconnect)", async () => {
    const ws = await socket()
    dispatchRun("txt2img", { type: "submitted", jobIds: ["job-1", "job-2"] })
    send(ws, { type: "job.started", job_id: "job-1", seq: 1 })
    useProgress.getState().started({ job_id: "job-1", seq: 1, steps: 10 })

    let resolveGet!: (value: JobDetail) => void
    const get = vi.spyOn(api.jobs, "get").mockReturnValueOnce(new Promise<JobDetail>((resolve) => (resolveGet = resolve)))

    // Queue event starts GET for queued job-2 while job-1 is running.
    send(ws, { type: "queue.changed", size: 1, paused: false, running: "job-1" })
    expect(get).toHaveBeenCalledWith("job-2")

    // Before GET resolves, live events start job-2 and advance its progress to step 7.
    send(ws, { type: "job.completed", job_id: "job-1", seq: 1, status: "completed", outputs: [] })
    send(ws, { type: "job.started", job_id: "job-2", seq: 2 })
    useProgress.getState().started({ job_id: "job-2", seq: 2, steps: 10 })
    useProgress.getState().progress({ job_id: "job-2", seq: 2, step: 7, steps: 10 })

    // Delayed GET response arrives with an older running snapshot at step 2.
    resolveGet({
      ...job("job-2", "running"),
      progress: { step: 2, steps: 10, eta: 5, job_no: 0, job_count: 1, text: null },
    })
    await Promise.resolve()
    await Promise.resolve()

    expect(useProgress.getState().running).toMatchObject({ jobId: "job-2", step: 7, steps: 10 })
  })

  it("bounds concurrent lookups and coalesces pending checks across repeated queue.changed events", async () => {
    const ws = await socket()
    const ids = Array.from({ length: 10 }, (_, i) => `j${i}`)
    dispatchRun("txt2img", { type: "submitted", jobIds: ids })
    send(ws, { type: "job.started", job_id: "j0", seq: 1 })

    let active = 0
    let maxActive = 0
    const counts = new Map<string, number>()
    const resolvers: Array<() => void> = []
    vi.spyOn(api.jobs, "get").mockImplementation((id) => {
      active++
      maxActive = Math.max(maxActive, active)
      counts.set(id, (counts.get(id) ?? 0) + 1)
      return new Promise<JobDetail>((resolve) => {
        resolvers.push(() => {
          active--
          resolve(job(id, "queued"))
        })
      })
    })

    // Fire 3 queue.changed events in rapid succession while all GETs are pending.
    send(ws, { type: "queue.changed", size: 9, paused: false, running: "j0" })
    send(ws, { type: "queue.changed", size: 9, paused: false, running: "j0" })
    send(ws, { type: "queue.changed", size: 9, paused: false, running: "j0" })

    expect(active).toBe(MAX_CONCURRENT_CHECKS)
    expect(maxActive).toBe(MAX_CONCURRENT_CHECKS)

    // Drain all queued and follow-up lookups.
    while (resolvers.length > 0) {
      const resolve = resolvers.shift()!
      resolve()
      await Promise.resolve()
      await Promise.resolve()
    }

    expect(maxActive).toBe(MAX_CONCURRENT_CHECKS)
    // The 4 initially in-flight jobs ran 1 initial + 1 coalesced follow-up lookup each.
    for (const id of ["j1", "j2", "j3", "j4"]) expect(counts.get(id)).toBe(2)
    // The 5 jobs that waited in pendingChecks were coalesced into 1 lookup each.
    for (const id of ["j5", "j6", "j7", "j8", "j9"]) expect(counts.get(id)).toBe(1)
    expect(counts.has("j0")).toBe(false)
  })
})

// A stored repeat count is one the Repeat field can give (it takes at most 999 runs): a hand-edited
// 1e9 kept generating for good after a reload.
describe("a stored repeat count", () => {
  it("is within what the Repeat field gives", () => {
    sessionStorage.setItem(persistKey("txt2img"), JSON.stringify({ jobs: ["j"], forever: false, repeatLeft: 1e9 }))
    expect(persistedRun("txt2img").repeatLeft).toBe(MAX_RUNS - 1)
    sessionStorage.removeItem(persistKey("txt2img"))
  })
})

// A stored run is read back on every load: a damaged one (cut short, edited by hand, another app on
// this origin) must restore no run rather than throw before the page has started.
describe("a damaged stored run", () => {
  afterEach(() => sessionStorage.removeItem(persistKey("txt2img")))

  it.each(["{not json", "null", "5", '"j1"', '{"jobs": "j1", "forever": "yes", "repeatLeft": "3"}', '{"jobs": [1, null], "repeatLeft": null}'])("restores no run from %s", (raw) => {
    sessionStorage.setItem(persistKey("txt2img"), raw)
    expect(persistedRun("txt2img")).toEqual({ jobs: [], forever: false, repeatLeft: 0 })
  })
})

describe("HTTP polling fallback when WebSocket is unhealthy", () => {
  afterEach(() => {
    vi.useRealTimers()
  })

  it("polls active jobs via HTTP while WS is reconnecting and stops once jobs finish", async () => {
    vi.useFakeTimers()
    const ws = await socket()
    vi.spyOn(api.jobs, "create").mockResolvedValue(created("p1"))
    vi.spyOn(api.queue, "status").mockResolvedValue({ size: 0, paused: false, running: "p1" })
    const get = vi
      .spyOn(api.jobs, "get")
      .mockResolvedValueOnce({
        ...job("p1", "running"),
        progress: { step: 3, steps: 10, eta: 5, job_no: 0, job_count: 1, text: null },
      })
      .mockResolvedValueOnce(job("p1", "completed", [{ id: "out-poll", kind: "image" }]))

    dispatchRun("txt2img", { type: "generate" })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["p1"]))

    // Drop the WebSocket while a job is active.
    ws.drop()
    expect(useWs.getState().status).toBe("reconnecting")

    // First poll: updates progress from JobDetail.
    await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS)
    expect(get).toHaveBeenCalledTimes(1)
    expect(useProgress.getState().running).toMatchObject({ jobId: "p1", step: 3, steps: 10 })
    expect(phaseOf(useRuns.getState().runs.txt2img)).toBe("running")

    // Second poll: settles completed job, files outputs, and stops polling.
    await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS)
    expect(get).toHaveBeenCalledTimes(2)
    expect(phaseOf(useRuns.getState().runs.txt2img)).toBe("idle")
    expect(useSession.getState().items.map((item) => item.fileId)).toEqual(["out-poll"])

    // No extra polls after idle.
    await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS * 3)
    expect(get).toHaveBeenCalledTimes(2)
  })

  it("does not let stale queue.status(running: null) wipe freshly reconciled progress in runPoll", async () => {
    vi.useFakeTimers()
    const ws = await socket()
    vi.spyOn(api.jobs, "create").mockResolvedValue(created("job-race"))

    let resolveQueue!: (value: { size: number; paused: boolean; running: string | null }) => void
    const queuePromise = new Promise<{ size: number; paused: boolean; running: string | null }>((resolve) => {
      resolveQueue = resolve
    })
    let resolveJob!: (value: JobDetail) => void
    const jobPromise = new Promise<JobDetail>((resolve) => {
      resolveJob = resolve
    })
    const queueSpy = vi.spyOn(api.queue, "status").mockReturnValue(queuePromise)
    const jobSpy = vi.spyOn(api.jobs, "get").mockReturnValue(jobPromise)

    dispatchRun("txt2img", { type: "generate" })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["job-race"]))

    ws.drop()
    expect(useWs.getState().status).toBe("reconnecting")

    // Trigger first HTTP fallback poll; both requests start.
    await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS)
    expect(jobSpy).toHaveBeenCalledWith("job-race")
    expect(queueSpy).toHaveBeenCalledTimes(1)

    // Jobs endpoint resolves first with active progress, then stale queue.status resolves with running: null.
    resolveJob({
      ...job("job-race", "running"),
      progress: { step: 4, steps: 10, eta: 3, job_no: 0, job_count: 1, text: null },
    })
    await Promise.resolve()
    await Promise.resolve()

    resolveQueue({ size: 0, paused: false, running: null })
    await Promise.resolve()
    await Promise.resolve()

    expect(useProgress.getState().running?.jobId).toBe("job-race")
    expect(useProgress.getState().running?.step).toBe(4)
  })

  it.each(["open", "reconnecting"] as const)("ignores a pre-reconnect queue snapshot with the socket now %s", async (status) => {
    vi.useFakeTimers()
    const ws = await socket()
    vi.spyOn(api.jobs, "create").mockResolvedValue(created("local-job"))
    serverJobs({ "local-job": job("local-job", "queued") })
    let resolveQueue!: (value: { size: number; paused: boolean; running: string | null }) => void
    const queue = vi.spyOn(api.queue, "status").mockReturnValue(new Promise((resolve) => (resolveQueue = resolve)))

    dispatchRun("txt2img", { type: "generate" })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["local-job"]))
    ws.drop()
    await vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS)
    expect(queue).toHaveBeenCalledTimes(1)

    const replacement = FakeSocket.instances[1]!
    replacement.open()
    // The app bridge can show a job submitted from another client, not owned by a form here.
    useProgress.getState().progress({ job_id: "other-job", seq: 2, step: 4, steps: 10 })
    if (status === "reconnecting") replacement.drop()
    expect(useWs.getState().status).toBe(status)

    resolveQueue({ size: 0, paused: false, running: null })
    await vi.advanceTimersByTimeAsync(0)
    expect(useProgress.getState().running).toMatchObject({ jobId: "other-job", step: 4 })
  })
})
