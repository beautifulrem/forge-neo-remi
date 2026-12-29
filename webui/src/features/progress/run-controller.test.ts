import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { toast } from "sonner"
import { tabSchema } from "@/api/mock/fixtures"
import { api } from "@/api/endpoints"
import { ApiError, RequestError } from "@/api/http"
import { useProgress } from "@/api/progress"
import { keys, queryClient } from "@/api/queries"
import { useWs } from "@/api/ws"
import { FakeSocket } from "@/test/fake-socket"
import { useSession, wireSessionResults } from "@/features/gallery/session-store"
import { dispatchRun, persistKey, resetRunControllers, upscaleResult, useRuns, wireRunControllers } from "./run-controller"
import { phaseOf } from "./run-machine"
import { created, jobOf } from "@/test/api-fixtures"
import type { components } from "@/api/gen/schema"
type JobCreated = components["schemas"]["JobCreated"]

async function socket() {
  useWs.getState().connect()
  await vi.waitFor(() => expect(FakeSocket.instances.length).toBeGreaterThan(0))
  const ws = FakeSocket.instances.at(-1)!
  ws.open()
  return (event: object) => ws.receive(JSON.stringify(event))
}

describe("run controller", () => {
  beforeEach(() => {
    FakeSocket.instances = []
    vi.stubGlobal("WebSocket", FakeSocket)
    resetRunControllers()
    wireRunControllers()
    queryClient.setQueryData(keys.schema("txt2img"), tabSchema("txt2img"))
  })
  afterEach(() => {
    useWs.getState().disconnect()
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it("submits, follows the job's events and persists the jobs in flight", async () => {
    const send = await socket()
    vi.spyOn(api.jobs, "create").mockResolvedValue({ job_id: "j1", job_ids: ["j1"], seq: 1 })
    dispatchRun("txt2img", { type: "generate" })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1"]))
    expect(JSON.parse(sessionStorage.getItem(persistKey("txt2img"))!)).toEqual({ jobs: ["j1"], forever: false, repeatLeft: 0 })
    send({ type: "job.started", job_id: "j1", seq: 1 })
    expect(phaseOf(useRuns.getState().runs.txt2img)).toBe("running")
    send({ type: "job.completed", job_id: "j1", seq: 1, status: "completed", outputs: [] })
    expect(phaseOf(useRuns.getState().runs.txt2img)).toBe("idle")
    expect(sessionStorage.getItem(persistKey("txt2img"))).toBeNull()
  })

  it("sends a double click's two requests with one key, and a press after the answer with its own", async () => {
    const create = vi.spyOn(api.jobs, "create").mockResolvedValue(created("j1"))
    const now = vi.spyOn(Date, "now").mockReturnValue(10_000)
    dispatchRun("txt2img", { type: "generate" })
    now.mockReturnValue(10_250)
    dispatchRun("txt2img", { type: "generate" })
    await vi.waitFor(() => expect(create).toHaveBeenCalledTimes(2))
    const [first, second] = create.mock.calls.map((call) => call[1])
    expect(first).toMatch(/^[\w-]{16,}$/)
    expect(second).toBe(first)
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.pending).toBe(0))
    expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1"])

    create.mockResolvedValue(created("j2"))
    now.mockReturnValue(10_300) // within 400 ms, but the first press has its answer: another job
    dispatchRun("txt2img", { type: "generate" })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1", "j2"]))
    expect(create.mock.calls[2]![1]).not.toBe(first)
  })

  it("does not send a job whose required inputs are empty: marks them and says why", async () => {
    queryClient.setQueryData(keys.schema("img2img"), tabSchema("img2img"))
    const { getFormStore } = await import("@/ui/form-store")
    const { tabOwners } = await import("@/ui/tab")
    const store = getFormStore("img2img")
    store.getState().load(tabOwners(tabSchema("img2img")))
    const create = vi.spyOn(api.jobs, "create")
    const { toast } = await import("sonner")
    const error = vi.spyOn(toast, "error")
    dispatchRun("img2img", { type: "generate" })
    await vi.waitFor(() => expect(store.getState().errors.core?.init_img).toEqual([{ message: "an image is required" }]))
    expect(create).not.toHaveBeenCalled()
    expect(error).toHaveBeenCalledWith("Some parameters are invalid", { description: "Image for img2img: an image is required" })
    expect(phaseOf(useRuns.getState().runs.img2img)).toBe("idle")
  })

  it("upscales a result with the form's values and puts the result in its place", async () => {
    const send = await socket()
    wireSessionResults()
    useSession.getState().clear()
    useSession.getState().addJob({ jobId: "old", tab: "txt2img", outputs: [{ id: "out-1", kind: "image" }, { id: "out-2", kind: "image" }] })
    const create = vi.spyOn(api.jobs, "create").mockResolvedValue({ job_id: "up", job_ids: ["up"], seq: 3 })
    upscaleResult({ fileId: "out-1", key: "old:0" })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["up"]))
    expect(create.mock.calls[0]![0]).toMatchObject({ tab: "txt2img", upscale_from: "out-1" })
    const completed = { type: "job.completed", job_id: "up", seq: 3, status: "completed", outputs: [{ id: "out-3", kind: "image" as const }] }
    send(completed)
    useProgress.getState().completed(completed) // what app/ws-bridge does
    // hires_button_gallery_insert is off by default: the upscaled image replaces its source
    expect(useSession.getState().items.map((item) => item.fileId)).toEqual(["out-3", "out-2"])
    expect(useSession.getState().selected).toBe("up:0")
  })

  it("replays events of a job that finished before the POST answer", async () => {
    const send = await socket()
    let answer!: (value: JobCreated) => void
    vi.spyOn(api.jobs, "create").mockReturnValue(new Promise((resolve) => (answer = resolve)))
    dispatchRun("txt2img", { type: "generate" })
    send({ type: "job.started", job_id: "fast", seq: 2 })
    send({ type: "job.completed", job_id: "fast", seq: 2, outputs: [] })
    answer(created("fast"))
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.pending).toBe(0))
    expect(useRuns.getState().runs.txt2img.jobs).toEqual([])
    expect(phaseOf(useRuns.getState().runs.txt2img)).toBe("idle")
  })

  it("an interrupted job (completed, status interrupted) ends generate forever", async () => {
    const send = await socket()
    vi.spyOn(api.jobs, "create").mockResolvedValue(created("f1"))
    const interrupt = vi.spyOn(api.jobs, "interrupt").mockResolvedValue(jobOf("f1", "interrupted"))
    dispatchRun("txt2img", { type: "forever", on: true })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["f1"]))
    send({ type: "job.started", job_id: "f1", seq: 3 })
    dispatchRun("txt2img", { type: "interrupt" })
    expect(interrupt).toHaveBeenCalledWith("f1")
    send({ type: "job.completed", job_id: "f1", seq: 3, status: "interrupted", outputs: [] })
    expect(useRuns.getState().runs.txt2img).toMatchObject({ forever: false, jobs: [], pending: 0 })
  })

  it("rolls back interrupting and shows a toast when interrupt fails with HTTP 500 or a network error", async () => {
    const send = await socket()
    vi.spyOn(api.jobs, "create").mockResolvedValue(created("j1"))
    const errorToast = vi.spyOn(toast, "error")
    const interruptSpy = vi.spyOn(api.jobs, "interrupt").mockRejectedValueOnce(new ApiError(500, "boom"))

    dispatchRun("txt2img", { type: "generate" })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1"]))
    send({ type: "job.started", job_id: "j1", seq: 1 })
    dispatchRun("txt2img", { type: "shortcut" })
    expect(phaseOf(useRuns.getState().runs.txt2img)).toBe("interrupting")

    await vi.waitFor(() => expect(phaseOf(useRuns.getState().runs.txt2img)).toBe("running"))
    expect(useRuns.getState().runs.txt2img).toMatchObject({ interrupting: false, restart: false })
    expect(errorToast).toHaveBeenCalledWith("Could not interrupt", { description: "The server ran into an error (500)." })

    // also handles network error (RequestError)
    errorToast.mockClear()
    interruptSpy.mockRejectedValueOnce(new RequestError(new TypeError("Failed to fetch")))
    dispatchRun("txt2img", { type: "interrupt" })
    await vi.waitFor(() => expect(phaseOf(useRuns.getState().runs.txt2img)).toBe("running"))
    expect(errorToast).toHaveBeenCalledWith("Could not interrupt", { description: "The server cannot be reached." })
  })

  it("sends only one interrupt request on repeated shortcut presses and preserves restart", async () => {
    const send = await socket()
    const create = vi.spyOn(api.jobs, "create").mockResolvedValueOnce(created("j1")).mockResolvedValueOnce(created("j2"))
    const interruptSpy = vi.spyOn(api.jobs, "interrupt").mockResolvedValue(jobOf("j1", "interrupted"))

    dispatchRun("txt2img", { type: "generate" })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1"]))
    send({ type: "job.started", job_id: "j1", seq: 1 })

    dispatchRun("txt2img", { type: "shortcut" })
    dispatchRun("txt2img", { type: "shortcut" })
    expect(interruptSpy).toHaveBeenCalledTimes(1)
    expect(useRuns.getState().runs.txt2img).toMatchObject({ interrupting: true, restart: true })

    send({ type: "job.completed", job_id: "j1", seq: 1, status: "interrupted", outputs: [] })
    await vi.waitFor(() => expect(create).toHaveBeenCalledTimes(2))
    expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j2"])
  })

  it("shows a toast when skip fails with a non-404 error while keeping the active run intact", async () => {
    const send = await socket()
    vi.spyOn(api.jobs, "create").mockResolvedValue(created("j1"))
    vi.spyOn(api.jobs, "skip").mockRejectedValue(new ApiError(500, "boom"))
    const errorToast = vi.spyOn(toast, "error")

    dispatchRun("txt2img", { type: "generate" })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1"]))
    send({ type: "job.started", job_id: "j1", seq: 1 })
    dispatchRun("txt2img", { type: "skip" })

    await vi.waitFor(() => expect(errorToast).toHaveBeenCalledWith("Could not skip", { description: "The server ran into an error (500)." }))
    expect(phaseOf(useRuns.getState().runs.txt2img)).toBe("running")
    expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1"])
  })

  it("restores failed queued cancels in state and sessionStorage and deduplicates batch cancel toasts", async () => {
    const send = await socket()
    const create = vi.spyOn(api.jobs, "create")
    create.mockResolvedValueOnce(created("j1")).mockResolvedValueOnce(created("j2")).mockResolvedValueOnce(created("j3"))
    vi.spyOn(api.jobs, "interrupt").mockResolvedValue(jobOf("j1", "interrupted"))
    vi.spyOn(api.jobs, "remove").mockRejectedValue(new ApiError(500, "boom"))
    const errorToast = vi.spyOn(toast, "error")

    dispatchRun("txt2img", { type: "generate", key: "k1", at: 1000 })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1"]))
    send({ type: "job.started", job_id: "j1", seq: 1 })
    dispatchRun("txt2img", { type: "generate", key: "k2", at: 2000 })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1", "j2"]))
    dispatchRun("txt2img", { type: "generate", key: "k3", at: 3000 })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1", "j2", "j3"]))

    dispatchRun("txt2img", { type: "interrupt" })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1", "j2", "j3"]))
    expect(JSON.parse(sessionStorage.getItem(persistKey("txt2img"))!)).toMatchObject({ jobs: ["j1", "j2", "j3"] })
    expect(errorToast).toHaveBeenCalledTimes(1)
    expect(errorToast).toHaveBeenCalledWith("Could not cancel the job", { description: "The server ran into an error (500)." })
  })

  it("treats HTTP 404 as benign for interrupt, skip, and cancel without showing error toasts", async () => {
    const send = await socket()
    const create = vi.spyOn(api.jobs, "create")
    create.mockResolvedValueOnce(created("j1")).mockResolvedValueOnce(created("j2"))
    vi.spyOn(api.jobs, "skip").mockRejectedValue(new ApiError(404, "not found"))
    vi.spyOn(api.jobs, "interrupt").mockRejectedValue(new ApiError(404, "not found"))
    vi.spyOn(api.jobs, "remove").mockRejectedValue(new ApiError(404, "not found"))
    const errorToast = vi.spyOn(toast, "error")

    dispatchRun("txt2img", { type: "generate", key: "k1", at: 1000 })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1"]))
    send({ type: "job.started", job_id: "j1", seq: 1 })
    dispatchRun("txt2img", { type: "generate", key: "k2", at: 2000 })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1", "j2"]))

    dispatchRun("txt2img", { type: "skip" })
    dispatchRun("txt2img", { type: "interrupt" })
    await new Promise((resolve) => setTimeout(resolve, 20))

    expect(errorToast).not.toHaveBeenCalled()
    expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1"])
  })

  it("does not re-add a finished job when its deferred DELETE rejects after the terminal event arrives", async () => {
    const send = await socket()
    const create = vi.spyOn(api.jobs, "create")
    create.mockResolvedValueOnce(created("j1")).mockResolvedValueOnce(created("j2"))
    vi.spyOn(api.jobs, "interrupt").mockResolvedValue(jobOf("j1", "interrupted"))
    let rejectDelete!: (error: unknown) => void
    vi.spyOn(api.jobs, "remove").mockReturnValue(
      new Promise<undefined>((_, reject) => {
        rejectDelete = reject
      }),
    )
    vi.spyOn(toast, "error").mockImplementation(() => "")

    dispatchRun("txt2img", { type: "generate", key: "k1", at: 1000 })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1"]))
    send({ type: "job.started", job_id: "j1", seq: 1 })
    dispatchRun("txt2img", { type: "generate", key: "k2", at: 2000 })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1", "j2"]))

    dispatchRun("txt2img", { type: "interrupt" })
    expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1"])

    // j2 finishes while its DELETE is still in flight; then j1 finishes.
    send({ type: "job.completed", job_id: "j2", seq: 2, status: "completed", outputs: [] })
    send({ type: "job.completed", job_id: "j1", seq: 1, status: "interrupted", outputs: [] })
    expect(phaseOf(useRuns.getState().runs.txt2img)).toBe("idle")

    // Deferred DELETE for j2 now rejects: finished j2 must NOT reappear.
    rejectDelete(new ApiError(500, "boom"))
    await new Promise((resolve) => setTimeout(resolve, 10))
    expect(useRuns.getState().runs.txt2img.jobs).toEqual([])
    expect(phaseOf(useRuns.getState().runs.txt2img)).toBe("idle")
    expect(sessionStorage.getItem(persistKey("txt2img"))).toBeNull()
  })

  it("keeps a truly failed cancellation retryable when deferred DELETE rejects before completion", async () => {
    vi.spyOn(api.jobs, "create").mockResolvedValueOnce(created("j1"))
    let rejectDelete!: (error: unknown) => void
    const removeSpy = vi
      .spyOn(api.jobs, "remove")
      .mockReturnValueOnce(
        new Promise<undefined>((_, reject) => {
          rejectDelete = reject
        }),
      )
      .mockResolvedValueOnce(undefined)
    vi.spyOn(toast, "error").mockImplementation(() => "")

    dispatchRun("txt2img", { type: "generate", key: "k1", at: 1000 })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1"]))

    dispatchRun("txt2img", { type: "interrupt" })
    expect(useRuns.getState().runs.txt2img.jobs).toEqual([])

    // Deferred DELETE rejects: j1 is restored and remains retryable.
    rejectDelete(new ApiError(500, "boom"))
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1"]))
    expect(phaseOf(useRuns.getState().runs.txt2img)).toBe("queued")
    expect(JSON.parse(sessionStorage.getItem(persistKey("txt2img"))!)).toMatchObject({ jobs: ["j1"] })

    // Retrying Interrupt cancels j1 cleanly.
    dispatchRun("txt2img", { type: "interrupt" })
    await vi.waitFor(() => expect(removeSpy).toHaveBeenCalledTimes(2))
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.cancelling).toEqual([]))
    expect(useRuns.getState().runs.txt2img.jobs).toEqual([])
    expect(phaseOf(useRuns.getState().runs.txt2img)).toBe("idle")
  })

  it("restores failed cancels in queue order when deferred DELETEs reject in reverse order", async () => {
    const create = vi.spyOn(api.jobs, "create")
    create.mockResolvedValueOnce(created("j1")).mockResolvedValueOnce(created("j2"))
    let rejectFirst!: (error: unknown) => void
    let rejectSecond!: (error: unknown) => void
    vi.spyOn(api.jobs, "remove").mockImplementation((id) =>
      new Promise<undefined>((_, reject) => {
        if (id === "j1") rejectFirst = reject
        else rejectSecond = reject
      }),
    )
    vi.spyOn(toast, "error").mockImplementation(() => "")

    dispatchRun("txt2img", { type: "generate", key: "k1", at: 1000 })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1"]))
    dispatchRun("txt2img", { type: "generate", key: "k2", at: 2000 })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1", "j2"]))

    dispatchRun("txt2img", { type: "interrupt" })
    rejectSecond(new ApiError(500, "boom"))
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j2"]))
    rejectFirst(new ApiError(500, "boom"))
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["j1", "j2"]))
    expect(JSON.parse(sessionStorage.getItem(persistKey("txt2img"))!)).toMatchObject({ jobs: ["j1", "j2"] })
  })

  it("shares the cancel toast budget across multiple dropped pending submissions from one interrupt", async () => {
    let answerFirst!: (value: JobCreated) => void
    let answerSecond!: (value: JobCreated) => void
    vi.spyOn(api.jobs, "create")
      .mockReturnValueOnce(new Promise((resolve) => (answerFirst = resolve)))
      .mockReturnValueOnce(new Promise((resolve) => (answerSecond = resolve)))
    const removeSpy = vi.spyOn(api.jobs, "remove").mockRejectedValue(new ApiError(500, "boom"))
    const errorToast = vi.spyOn(toast, "error").mockImplementation(() => "")

    dispatchRun("txt2img", { type: "generate", key: "k1", at: 1000 })
    dispatchRun("txt2img", { type: "generate", key: "k2", at: 2000 })
    dispatchRun("txt2img", { type: "interrupt" })

    answerFirst(created("d1"))
    answerSecond(created("d2"))
    await vi.waitFor(() => expect(removeSpy).toHaveBeenCalledTimes(2))
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.jobs).toEqual(["d1", "d2"]))
    expect(errorToast).toHaveBeenCalledTimes(1)
  })

  it("keeps a new upscale that answers before an interrupted shortcut submit", async () => {
    let answer!: (job: JobCreated) => void
    const create = vi.spyOn(api.jobs, "create").mockReturnValueOnce(new Promise((resolve) => (answer = resolve))).mockResolvedValueOnce(created("upscale"))
    const remove = vi.spyOn(api.jobs, "remove").mockResolvedValue(undefined)
    dispatchRun("txt2img", { type: "shortcut" })
    await vi.waitFor(() => expect(create).toHaveBeenCalledTimes(1))
    dispatchRun("txt2img", { type: "interrupt" })
    upscaleResult({ fileId: "out-1", key: "source:0" })
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.pending).toBe(1))
    answer(created("old"))
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.pending).toBe(0))
    expect(remove.mock.calls).toEqual([["old"]])
    expect(useRuns.getState().runs.txt2img.jobs).toEqual(["upscale"])
  })

  it("bounds the wait for a stalled DELETE and never sends the interrupt twice", async () => {
    vi.useFakeTimers()
    try {
      dispatchRun("txt2img", { type: "submitted", jobIds: ["r", "q"] })
      dispatchRun("txt2img", { type: "started", jobId: "r" })
      let finish!: (value: undefined) => void
      vi.spyOn(api.jobs, "remove").mockReturnValue(new Promise<undefined>((resolve) => (finish = resolve)))
      const interrupt = vi.spyOn(api.jobs, "interrupt").mockResolvedValue(jobOf("r", "running"))
      dispatchRun("txt2img", { type: "interrupt" })
      expect(interrupt).not.toHaveBeenCalled()
      await vi.advanceTimersByTimeAsync(2000)
      expect(interrupt).toHaveBeenCalledWith("r")
      expect(useRuns.getState().runs.txt2img.cancelling).toEqual(["q"])
      finish(undefined)
      await vi.advanceTimersByTimeAsync(0)
      expect(useRuns.getState().runs.txt2img.cancelling).toEqual([])
      expect(interrupt).toHaveBeenCalledTimes(1)
    } finally {
      vi.useRealTimers()
    }
  })

  it("awaits queued job cancellations (resolved or rejected) before interrupting the running job", async () => {
    const send = await socket()
    dispatchRun("txt2img", { type: "submitted", jobIds: ["r1", "q1", "q2"] })
    send({ type: "job.started", job_id: "r1", seq: 1 })

    const deferred = new Map<string, { resolve: () => void; reject: (err: Error) => void }>()
    const remove = vi.spyOn(api.jobs, "remove").mockImplementation(
      (id) =>
        new Promise<undefined>((resolve, reject) => {
          deferred.set(id, { resolve: () => resolve(undefined), reject })
        }),
    )
    const interrupt = vi.spyOn(api.jobs, "interrupt").mockResolvedValue(jobOf("r1", "interrupted"))
    const errorToast = vi.spyOn(toast, "error")

    dispatchRun("txt2img", { type: "interrupt" })

    expect(remove.mock.calls.map(([id]) => id)).toEqual(["q1", "q2"])
    expect(interrupt).not.toHaveBeenCalled()

    // First cancel resolves; interrupt must still wait for the second cancel.
    deferred.get("q1")!.resolve()
    await vi.waitFor(() => expect(useRuns.getState().runs.txt2img.cancelling).toEqual(["q2"]))
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(interrupt).not.toHaveBeenCalled()

    // Second cancel rejects with HTTP 404 (benign); interrupt runs once all cancels settle without toast or rollback.
    deferred.get("q2")!.reject(new ApiError(404, "not found"))
    await vi.waitFor(() => expect(interrupt).toHaveBeenCalledWith("r1"))
    expect(errorToast).not.toHaveBeenCalled()
    expect(useRuns.getState().runs.txt2img.jobs).toEqual(["r1"])
  })

  it("does not resurrect a queued job that finishes before its cancellation fails", async () => {
    const send = await socket()
    dispatchRun("txt2img", { type: "submitted", jobIds: ["r", "q"] })
    send({ type: "job.started", job_id: "r", seq: 1 })
    let reject!: (err: Error) => void
    vi.spyOn(api.jobs, "remove").mockReturnValue(new Promise<undefined>((_, fail) => (reject = fail)))
    const interrupt = vi.spyOn(api.jobs, "interrupt").mockResolvedValue(jobOf("r", "completed"))
    const errorToast = vi.spyOn(toast, "error")
    dispatchRun("txt2img", { type: "interrupt" })
    send({ type: "job.completed", job_id: "r", seq: 1, status: "completed", outputs: [] })
    send({ type: "job.started", job_id: "q", seq: 2 })
    send({ type: "job.completed", job_id: "q", seq: 2, status: "completed", outputs: [] })
    reject(new ApiError(500, "late response"))
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(interrupt).not.toHaveBeenCalled()
    expect(phaseOf(useRuns.getState().runs.txt2img)).toBe("idle")
    expect(sessionStorage.getItem(persistKey("txt2img"))).toBeNull()
    expect(errorToast).not.toHaveBeenCalled()
  })

  it("restores failed queued cancels in state and sessionStorage with a deduplicated toast instead of detaching them", async () => {
    const send = await socket()
    dispatchRun("txt2img", { type: "submitted", jobIds: ["r1", "q1", "q2"] })
    send({ type: "job.started", job_id: "r1", seq: 1 })

    const deferred = new Map<string, { reject: (err: Error) => void }>()
    vi.spyOn(api.jobs, "remove").mockImplementation(
      (id) =>
        new Promise<undefined>((_, reject) => {
          deferred.set(id, { reject })
        }),
    )
    const interrupt = vi.spyOn(api.jobs, "interrupt").mockResolvedValue(jobOf("r1", "interrupted"))
    const errorToast = vi.spyOn(toast, "error")

    dispatchRun("txt2img", { type: "interrupt" })
    expect(interrupt).not.toHaveBeenCalled()

    deferred.get("q1")!.reject(new ApiError(500, "boom"))
    deferred.get("q2")!.reject(new ApiError(500, "boom"))

    await vi.waitFor(() => expect(interrupt).toHaveBeenCalledWith("r1"))
    expect(useRuns.getState().runs.txt2img.jobs).toEqual(["r1", "q1", "q2"])
    expect(JSON.parse(sessionStorage.getItem(persistKey("txt2img"))!)).toMatchObject({ jobs: ["r1", "q1", "q2"] })
    expect(errorToast).toHaveBeenCalledTimes(1)
    expect(errorToast).toHaveBeenCalledWith("Could not cancel the job", { description: "The server ran into an error (500)." })

    // When r1 finishes, interrupting clears and q1/q2 remain tracked so they are not silently detached.
    send({ type: "job.completed", job_id: "r1", seq: 1, status: "interrupted", outputs: [] })
    expect(useRuns.getState().runs.txt2img).toMatchObject({ jobs: ["q1", "q2"], interrupting: false })
    expect(phaseOf(useRuns.getState().runs.txt2img)).toBe("queued")
  })
})
