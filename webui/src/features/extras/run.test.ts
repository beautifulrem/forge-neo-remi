import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { toast } from "sonner"
import { extrasSchema } from "@/api/mock/fixtures"
import { useProgress } from "@/api/progress"
import { keys, queryClient } from "@/api/queries"
import { getFormStore } from "@/ui/form-store"
import { registerPendingWrite } from "@/ui/pending-writes"
import { claimTabId, TAB_CHANNEL, TAB_ID_KEY, type TabClaim } from "@/lib/tab-identity"
import { tabOwners } from "@/ui/tab"
import { recordApiFetch } from "@/test/fetch-recorder"
import { finishExtras, interruptExtras, resetExtrasRuns, resyncExtras, runExtras, singleSource, useExtrasRuns, wireExtrasRuns } from "./run"

const mockFetch = (answer: (method: string, path: string) => [number, unknown]) =>
  recordApiFetch(({ method, path }) => {
    const [status, body] = answer(method, path)
    return { status, body }
  })

describe("extras runs", () => {
  beforeEach(() => {
    resetExtrasRuns()
    useProgress.setState({ running: null, owned: {}, last: {}, orphans: {} })
    queryClient.setQueryData(keys.schema("extras"), extrasSchema)
    getFormStore("extras").getState().load(tabOwners(extrasSchema))
  })
  afterEach(() => vi.restoreAllMocks())

  it("knows the single source image", () => {
    expect(singleSource({ mode: "Single Image", image: "up1" })).toBe("up1")
    expect(singleSource({ image: "up1" })).toBe("up1")
    expect(singleSource({ mode: "Batch Process", image: "up1" })).toBeNull()
    expect(singleSource({ mode: "Single Image", image: null })).toBeNull()
  })

  it("submits the form, follows the job and keeps its source for the comparison", async () => {
    wireExtrasRuns()
    const calls = mockFetch(() => [201, { job_id: "x1", job_ids: ["x1"], seq: 3 }])
    getFormStore("extras").getState().setValue("core", "image", "up9")
    await runExtras()
    const body = calls[0]!.body as { tab: string; core: { image: string } }
    expect(body.tab).toBe("extras")
    expect(body.core.image).toBe("up9")
    expect(useExtrasRuns.getState().jobs).toEqual(["x1"])
    expect(useProgress.getState().owned).toEqual({ x1: "extras" })

    // The WebSocket bridge reports the result through the progress store.
    useProgress.getState().completed({ job_id: "x1", outputs: [{ id: "out1", kind: "image" }], infotext: "Postprocess upscale by: 4" })
    const [result] = useExtrasRuns.getState().results
    expect(result).toMatchObject({ jobId: "x1", source: "up9", info: "Postprocess upscale by: 4" })
    expect(result!.outputs.map((output) => output.id)).toEqual(["out1"])
    expect(useExtrasRuns.getState().jobs).toEqual([])
  })

  it("sends one request for a second press while the first has no answer", async () => {
    const calls = mockFetch(() => [201, { job_id: "x1", job_ids: ["x1"], seq: 3 }])
    getFormStore("extras").getState().setValue("core", "image", "up9")
    await Promise.all([runExtras(), runExtras()])
    expect(calls.filter((call) => call.method === "POST")).toHaveLength(1)
    expect(useExtrasRuns.getState().jobs).toEqual(["x1"])
  })


  // Process pressed while the source image was still uploading said "an image is required": the
  // run checked the form before the upload had set it.
  it("waits for a value still being written (an upload) before it checks and sends the form", async () => {
    const calls = mockFetch(() => [201, { job_id: "x2", job_ids: ["x2"], seq: 4 }])
    let land!: () => void
    const upload = new Promise<void>((resolve) => (land = resolve))
    const unregister = registerPendingWrite("extras", () => upload)
    try {
      const first = runExtras()
      const second = runExtras() // a second press while it waits queues nothing more
      await new Promise((resolve) => setTimeout(resolve, 10))
      expect(calls).toEqual([])
      getFormStore("extras").getState().setValue("core", "image", "up7")
      land()
      await Promise.all([first, second])
    } finally {
      unregister()
    }
    expect(calls.filter((call) => call.method === "POST" && call.path === "/jobs")).toHaveLength(1)
    expect((calls[0]!.body as { core: { image: string } }).core.image).toBe("up7")
    expect(getFormStore("extras").getState().errors.core?.image).toBeUndefined()
  })

  it("marks rejected values on the form", async () => {
    mockFetch(() => [422, { errors: [{ owner: "core", param: "image", message: "an image is required" }] }])
    await runExtras()
    expect(getFormStore("extras").getState().errors.core?.image).toEqual([{ message: "an image is required" }])
    expect(useExtrasRuns.getState().jobs).toEqual([])
  })

  it("interrupts the running job, settles confirmed-removed queued jobs locally, and clears interrupting when the running job finishes", async () => {
    const calls = mockFetch((method, path) => (method === "GET" && path === "/jobs/b" ? [404, { detail: "not found" }] : [200, {}]))
    useExtrasRuns.setState({ jobs: ["a", "b"], sources: { a: "up1", b: "up2" } })
    useProgress.setState({ running: { jobId: "a", step: 0, steps: 0 } })
    interruptExtras()
    expect(useExtrasRuns.getState().interrupting).toBe(true)
    await vi.waitFor(() => expect(calls.map((call) => `${call.method} ${call.path}`).sort()).toEqual(["DELETE /jobs/b", "GET /jobs/b", "POST /jobs/a/interrupt"]))
    // queued job b is settled locally once GET confirms it was removed
    await vi.waitFor(() => expect(useExtrasRuns.getState().jobs).toEqual(["a"]))
    expect(useExtrasRuns.getState().sources).toEqual({ a: "up1" })
    // stays interrupting until the running job finishes
    expect(useExtrasRuns.getState().interrupting).toBe(true)
    finishExtras({ jobId: "a", outputs: [] })
    expect(useExtrasRuns.getState().interrupting).toBe(false)
    expect(useExtrasRuns.getState().jobs).toEqual([])
  })

  it("clears interrupting when the interrupted job finishes even if a new job was queued afterward", async () => {
    const calls = mockFetch((method, path) => (method === "GET" && path === "/jobs/b" ? [404, { detail: "not found" }] : [200, {}]))
    useExtrasRuns.setState({ jobs: ["a"], sources: { a: "up1" } })
    useProgress.setState({ running: { jobId: "a", step: 0, steps: 0 } })

    interruptExtras()
    expect(useExtrasRuns.getState().interrupting).toBe(true)
    await vi.waitFor(() => expect(calls.map((call) => `${call.method} ${call.path}`)).toEqual(["POST /jobs/a/interrupt"]))

    // User queues B while A is still interrupting.
    useExtrasRuns.setState((s) => ({ jobs: [...s.jobs, "b"], sources: { ...s.sources, b: "up2" } }))
    finishExtras({ jobId: "a", outputs: [] })
    expect(useExtrasRuns.getState().jobs).toEqual(["b"])
    expect(useExtrasRuns.getState().interrupting).toBe(false)

    // B can now be interrupted.
    interruptExtras()
    await vi.waitFor(() => expect(calls.map((call) => `${call.method} ${call.path}`)).toEqual(["POST /jobs/a/interrupt", "DELETE /jobs/b", "GET /jobs/b"]))
    await vi.waitFor(() => expect(useExtrasRuns.getState().interrupting).toBe(false))
    expect(useExtrasRuns.getState().jobs).toEqual([])
  })

  it("keeps tracking an Extras job and its source when DELETE signals a running job (DELETE resolves before terminal event)", async () => {
    let resolveDelete!: () => void
    const deferredDelete = new Promise<undefined>((resolve) => {
      resolveDelete = () => resolve(undefined)
    })
    const { api } = await import("@/api/endpoints")
    vi.spyOn(api.jobs, "remove").mockReturnValue(deferredDelete)
    vi.spyOn(api.jobs, "get").mockResolvedValue({ id: "b", status: "running", outputs: [] } as never)

    useExtrasRuns.setState({ jobs: ["b"], sources: { b: "up2" } })
    interruptExtras()
    expect(useExtrasRuns.getState().interrupting).toBe(true)

    resolveDelete()
    await new Promise((resolve) => setTimeout(resolve, 10))
    // Still tracked with its source while waiting for the terminal event.
    expect(useExtrasRuns.getState().jobs).toEqual(["b"])
    expect(useExtrasRuns.getState().sources).toEqual({ b: "up2" })
    expect(useExtrasRuns.getState().interrupting).toBe(true)

    finishExtras({ jobId: "b", outputs: [{ id: "partial-1", kind: "image" }], infotext: "partial" })
    expect(useExtrasRuns.getState().jobs).toEqual([])
    expect(useExtrasRuns.getState().interrupting).toBe(false)
    expect(useExtrasRuns.getState().results[0]).toMatchObject({
      jobId: "b",
      source: "up2",
      info: "partial",
      outputs: [{ id: "partial-1", kind: "image" }],
    })
  })

  it("preserves partial Extras results and source when the terminal event arrives before deferred DELETE resolves", async () => {
    let resolveDelete!: () => void
    const deferredDelete = new Promise<undefined>((resolve) => {
      resolveDelete = () => resolve(undefined)
    })
    const { api } = await import("@/api/endpoints")
    vi.spyOn(api.jobs, "remove").mockReturnValue(deferredDelete)
    const getSpy = vi.spyOn(api.jobs, "get")

    useExtrasRuns.setState({ jobs: ["b"], sources: { b: "up2" } })
    interruptExtras()
    expect(useExtrasRuns.getState().interrupting).toBe(true)

    // Terminal event with partial output arrives while DELETE is still in flight.
    finishExtras({ jobId: "b", outputs: [{ id: "partial-2", kind: "image" }], infotext: "partial" })
    expect(useExtrasRuns.getState().jobs).toEqual([])
    expect(useExtrasRuns.getState().interrupting).toBe(false)
    expect(useExtrasRuns.getState().results[0]).toMatchObject({
      jobId: "b",
      source: "up2",
      outputs: [{ id: "partial-2", kind: "image" }],
    })

    resolveDelete()
    await new Promise((resolve) => setTimeout(resolve, 10))
    expect(getSpy).not.toHaveBeenCalled()
    expect(useExtrasRuns.getState().results[0]).toMatchObject({ jobId: "b", source: "up2" })
    expect(useExtrasRuns.getState().interrupting).toBe(false)
  })

  it("settles a terminal interrupt response when the socket missed the completion", async () => {
    const calls = mockFetch(() => [200, { id: "a", status: "interrupted", outputs: [{ id: "out", kind: "image" }], infotext: "partial" }])
    useExtrasRuns.setState({ jobs: ["a"], sources: { a: "original" } })
    useProgress.setState({ running: { jobId: "a", step: 1, steps: 3 } })
    interruptExtras()
    await vi.waitFor(() => expect(useExtrasRuns.getState().interrupting).toBe(false))
    expect(calls.map((call) => call.path)).toEqual(["/jobs/a/interrupt"])
    expect(useProgress.getState().running).toBeNull()
    expect(useExtrasRuns.getState()).toMatchObject({
      jobs: [],
      sources: {},
      results: [{ jobId: "a", source: "original", info: "partial", outputs: [{ id: "out", kind: "image" }] }],
    })
  })

  it("records partial Extras results with source when GET after DELETE returns a terminal job", async () => {
    const { api } = await import("@/api/endpoints")
    vi.spyOn(api.jobs, "remove").mockResolvedValue(undefined)
    vi.spyOn(api.jobs, "get").mockResolvedValue({
      id: "b",
      status: "interrupted",
      outputs: [{ id: "partial-3", kind: "image" }],
      infotext: "stopped early",
    } as never)

    useExtrasRuns.setState({ jobs: ["b"], sources: { b: "up2" } })
    interruptExtras()
    await vi.waitFor(() => expect(useExtrasRuns.getState().interrupting).toBe(false))
    expect(useExtrasRuns.getState().jobs).toEqual([])
    expect(useExtrasRuns.getState().results[0]).toMatchObject({
      jobId: "b",
      source: "up2",
      info: "stopped early",
      outputs: [{ id: "partial-3", kind: "image" }],
    })
  })

  it("does not let a late-settling older interruptExtras clear a newer interruption", async () => {
    let rejectFirst!: (error: unknown) => void
    let resolveSecond!: () => void
    const first = new Promise<void>((_, reject) => {
      rejectFirst = reject
    })
    const second = new Promise<void>((resolve) => {
      resolveSecond = resolve
    })
    const { api } = await import("@/api/endpoints")
    const spy = vi.spyOn(api.jobs, "interrupt").mockImplementation((id) => (id === "a" ? (first as never) : (second as never)))
    vi.spyOn(toast, "error").mockImplementation(() => "")

    useExtrasRuns.setState({ jobs: ["a"] })
    useProgress.setState({ running: { jobId: "a", step: 0, steps: 0 } })
    interruptExtras()
    expect(useExtrasRuns.getState().interrupting).toBe(true)

    // A finishes before its interrupt request settles; user starts and interrupts B.
    finishExtras({ jobId: "a", outputs: [] })
    expect(useExtrasRuns.getState().interrupting).toBe(false)
    useExtrasRuns.setState({ jobs: ["b"] })
    useProgress.setState({ running: { jobId: "b", step: 0, steps: 0 } })
    interruptExtras()
    expect(useExtrasRuns.getState().interrupting).toBe(true)

    // A's stale interrupt request now rejects; B's interruption must remain active.
    rejectFirst(new Error("network"))
    await new Promise((resolve) => setTimeout(resolve, 10))
    expect(useExtrasRuns.getState().interrupting).toBe(true)

    resolveSecond()
    await new Promise((resolve) => setTimeout(resolve, 10))
    expect(useExtrasRuns.getState().interrupting).toBe(true)
    finishExtras({ jobId: "b", outputs: [] })
    expect(useExtrasRuns.getState().interrupting).toBe(false)
    expect(spy).toHaveBeenCalledTimes(2)
  })

  it("clears interrupting and shows a toast when interruptExtras fails with a non-404 error", async () => {
    mockFetch(() => [500, { detail: "boom" }])
    const errorToast = vi.spyOn(toast, "error")
    useExtrasRuns.setState({ jobs: ["a"] })
    useProgress.setState({ running: { jobId: "a", step: 0, steps: 0 } })

    interruptExtras()
    expect(useExtrasRuns.getState().interrupting).toBe(true)
    await vi.waitFor(() => expect(useExtrasRuns.getState().interrupting).toBe(false))
    expect(errorToast).toHaveBeenCalledWith("Could not interrupt", { description: "The server ran into an error (500)." })
  })

  it("deduplicates cancel error toasts when multiple queued Extras jobs fail to cancel", async () => {
    mockFetch(() => [500, { detail: "boom" }])
    const errorToast = vi.spyOn(toast, "error")
    useExtrasRuns.setState({ jobs: ["q1", "q2"] })

    interruptExtras()
    await vi.waitFor(() => expect(useExtrasRuns.getState().interrupting).toBe(false))
    expect(errorToast).toHaveBeenCalledTimes(1)
    expect(errorToast).toHaveBeenCalledWith("Could not cancel the job", { description: "The server ran into an error (500)." })
  })

  it("treats HTTP 404 on interruptExtras as benign without a toast, clears interrupting, and reconciles the running job", async () => {
    mockFetch(() => [404, { detail: "not found" }])
    const errorToast = vi.spyOn(toast, "error")
    useExtrasRuns.setState({ jobs: ["a", "b"], sources: { a: "up1", b: "up2" } })
    useProgress.setState({ running: { jobId: "a", step: 0, steps: 0 } })

    interruptExtras()
    await vi.waitFor(() => expect(useExtrasRuns.getState().interrupting).toBe(false))
    expect(errorToast).not.toHaveBeenCalled()
    expect(useExtrasRuns.getState().jobs).toEqual([])
    expect(useExtrasRuns.getState().sources).toEqual({})
    expect(useProgress.getState().running).toBeNull()
  })

  it("keeps following a job while the server is unreachable and settles it once it answers", async () => {
    useExtrasRuns.setState({ jobs: ["j1"], sources: { j1: "up1" } })
    mockFetch(() => [502, { detail: "restarting" }])
    await resyncExtras()
    expect(useExtrasRuns.getState().jobs).toEqual(["j1"])

    vi.restoreAllMocks()
    mockFetch(() => [200, { id: "j1", status: "completed", outputs: [{ file_id: "o1", url: "/files/o1" }], infotext: "x" }])
    await resyncExtras()
    expect(useExtrasRuns.getState().jobs).toEqual([])
    expect(useExtrasRuns.getState().results[0]).toMatchObject({ jobId: "j1", source: "up1", info: "x" })
  })

  it("keeps the values a failed run refused, with their templates", async () => {
    // the page shows them in the UI language; the error text alone is English
    wireExtrasRuns()
    useExtrasRuns.setState({ jobs: ["x2"], sources: { x2: null } })
    useProgress.getState().track("x2", "extras")
    const refused = { owner: "core", param: "upscaler_1", message: "'Gone' is not one of the choices ('None')", template: "{{value}} is not one of the choices ({{choices}})", params: { value: "'Gone'", choices: "'None'" } }
    useProgress.getState().failed({ job_id: "x2", error: "core.upscaler_1: 'Gone' is not one of the choices ('None')", errors: [refused, { message: { a: 1 } }] })
    expect(useExtrasRuns.getState().results[0]).toMatchObject({ jobId: "x2", errors: [{ message: refused.message, template: refused.template, params: refused.params }] })
    // stored by hand: entries the page cannot read are dropped, the run is kept
    sessionStorage.setItem("remi-extras-runs", JSON.stringify({ state: { results: [{ jobId: "s", outputs: [], source: null, info: null, error: "x", errors: [{ message: 5 }, { message: "ok" }], at: 1 }], jobs: [], sources: {} }, version: 1 }))
    await useExtrasRuns.persist.rehydrate()
    expect(useExtrasRuns.getState().results.map((result) => result.errors)).toEqual([[{ message: "ok" }]])
    sessionStorage.clear()
  })

  it("reports a job the server no longer knows as gone", async () => {
    useExtrasRuns.setState({ jobs: ["j2"], sources: { j2: null } })
    mockFetch(() => [404, { detail: "no such job" }])
    await resyncExtras()
    expect(useExtrasRuns.getState().jobs).toEqual([])
    expect(useExtrasRuns.getState().results[0]?.error).toBeTruthy()
  })

  it("records a finished run when the session storage is full", () => {
    useExtrasRuns.setState({ jobs: ["job-1"], sources: { "job-1": null } })
    const write = Storage.prototype.setItem
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(function (this: Storage, key: string, value: string) {
      if (this === sessionStorage) throw new DOMException("The quota has been exceeded.", "QuotaExceededError")
      write.call(this, key, value)
    })
    expect(() => finishExtras({ jobId: "job-1", outputs: [] })).not.toThrow()
    expect(useExtrasRuns.getState().results.map((result) => result.jobId)).toEqual(["job-1"])
  })

  it("ignores jobs it did not queue", () => {
    finishExtras({ jobId: "other", outputs: [] })
    expect(useExtrasRuns.getState().results).toEqual([])
  })

  // sessionStorage edited by hand or by another app: an object where text or a number belongs
  // reached React as a child and took the Extras page down, on every reload of the tab
  it("drops stored runs the page cannot show", async () => {
    const run = { jobId: "j", outputs: [{ id: "o", kind: "image", width: 512, height: 512, infotext: "Steps: 2" }], source: null, info: null, at: 1 }
    const bad = [
      { ...run, jobId: "error", error: { detail: "x" } },
      { ...run, jobId: "size", outputs: [{ id: "o", kind: "image", width: { a: 1 }, height: 5 }] },
      { ...run, jobId: "fraction", outputs: [{ id: "o", kind: "image", width: 1.5 }] },
      { ...run, jobId: "infotext", outputs: [{ id: "o", kind: "image", infotext: { a: 1 } }] },
      { ...run, jobId: "role", outputs: [{ id: "o", kind: "image", role: ["x"] }] },
    ]
    sessionStorage.setItem("remi-extras-runs", JSON.stringify({ state: { results: [run, ...bad, { ...run, jobId: "plain", error: "failed", outputs: [{ id: "o", kind: "image" }] }], jobs: [], sources: {} }, version: 1 }))
    await useExtrasRuns.persist.rehydrate()
    expect(useExtrasRuns.getState().results.map((result) => result.jobId)).toEqual(["j", "plain"])
    sessionStorage.clear()
  })

  it("restores the session's runs when the page reloads", async () => {
    // rehydration runs inside create(), before the rest of the module is evaluated
    const result = { jobId: "j1", at: 1, source: null, info: "", error: "", outputs: [{ id: "o1", kind: "image", width: 64, height: 48, infotext: "", role: null, missing: false }] }
    sessionStorage.setItem("remi-extras-runs", JSON.stringify({ state: { results: [result], jobs: [], sources: {} }, version: 1 }))
    try {
      vi.resetModules()
      const fresh = (await import("./run")).useExtrasRuns.getState()
      expect(fresh.results.map((run) => run.jobId)).toEqual(["j1"])
    } finally {
      sessionStorage.removeItem("remi-extras-runs")
    }
  })
})

describe("extras jobs a page load left in flight", () => {
  let original: TabClaim | null = null
  afterEach(() => {
    original?.close()
    original = null
    vi.restoreAllMocks()
  })

  /** The tab `id`'s session storage names `jobs` in flight. */
  function store(id: string, jobs: string[]) {
    sessionStorage.setItem(TAB_ID_KEY, id)
    sessionStorage.setItem("remi-extras-runs", JSON.stringify({ state: { results: [], jobs, sources: Object.fromEntries(jobs.map((job) => [job, null])) }, version: 1 }))
  }

  /**
   * A new page load of the tab, with the session storage the last one left. An answer comes at
   * once, so a tab that expects one waits long; one that expects none waits briefly.
   */
  async function loadPage({ answered = false } = {}) {
    vi.resetModules()
    const identity = await import("@/lib/tab-identity")
    identity.resetTabIdentity({ wait: answered ? 5000 : 30 })
    const run = await import("./run")
    const { useProgress: progress } = await import("@/api/progress")
    return { run, progress, identity }
  }

  /** The tab `id` is open in another browser tab. */
  async function openElsewhere(id: string) {
    const storage = new Map([[TAB_ID_KEY, id]])
    original = claimTabId({ storage: { getItem: (key) => storage.get(key) ?? null, setItem: (key, value) => void storage.set(key, value) }, channel: new BroadcastChannel(TAB_CHANNEL), wait: 10 })
    expect(await original.owned).toBe(true)
  }

  it("are followed again after a reload of the same tab", async () => {
    const calls = mockFetch(() => [200, { id: "e1", status: "running", outputs: [] }])
    store("extras-reloaded", ["e1"])
    const { run, progress, identity } = await loadPage()
    try {
      run.wireExtrasRuns()
      await vi.waitFor(() => expect(calls.map((call) => call.path)).toContain("/jobs/e1"))
      expect(progress.getState().owned).toEqual({ e1: "extras" })
      expect(run.useExtrasRuns.getState().jobs).toEqual(["e1"])
    } finally {
      identity.resetTabIdentity()
    }
  })

  // Duplicating a tab copies its session storage: both tabs followed the job and kept its result.
  it("are left to the open tab a duplicated tab copied them from", async () => {
    await openElsewhere("extras-duplicated")
    const calls = mockFetch(() => [200, { id: "e2", status: "running", outputs: [] }])
    store("extras-duplicated", ["e2"])
    const { run, progress, identity } = await loadPage({ answered: true })
    try {
      run.wireExtrasRuns()
      await vi.waitFor(() => expect(run.useExtrasRuns.getState().jobs).toEqual([]))
      expect(run.useExtrasRuns.getState().sources).toEqual({})
      expect(progress.getState().owned).toEqual({})
      expect(calls).toEqual([])
    } finally {
      identity.resetTabIdentity()
    }
  })

  // The copy dropped them only when it showed the Extras page: its next reload took them.
  it("are dropped at boot by a copy that shows another page", async () => {
    await openElsewhere("extras-copied-elsewhere")
    store("extras-copied-elsewhere", ["e3"])
    const boot = await loadPage({ answered: true })
    try {
      const { forgetCopiedRuns } = await import("@/features/progress/copied-runs")
      await forgetCopiedRuns()
    } finally {
      boot.identity.resetTabIdentity()
    }
    // its next reload, the original still open
    const calls = mockFetch(() => [200, { id: "e3", status: "running", outputs: [] }])
    const { run, progress, identity } = await loadPage()
    try {
      expect(run.useExtrasRuns.getState().jobs).toEqual([])
      run.wireExtrasRuns()
      await new Promise((resolve) => setTimeout(resolve, 60))
      expect(progress.getState().owned).toEqual({})
      expect(calls).toEqual([])
    } finally {
      identity.resetTabIdentity()
    }
  })
})
