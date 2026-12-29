import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { toast } from "sonner"
import { tabSchema } from "@/api/mock/fixtures"
import { api } from "@/api/endpoints"
import { ApiError } from "@/api/http"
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
    await Promise.resolve()
    await Promise.resolve()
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
    await vi.waitFor(() => expect(interrupt).toHaveBeenCalledWith("r"))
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
