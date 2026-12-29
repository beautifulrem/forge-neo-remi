/** Job submission and queue contracts in the mock API. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { callMockApi as call } from "@/test/api-fixtures"

const job = { tab: "txt2img", core: { prompt: "a cat" }, scripts: {} }

describe("mock jobs", () => {
  beforeEach(() => call("POST", "/queue/pause"))
  afterEach(async () => {
    await call("POST", "/interrupt", { clear_queue: true })
    if (vi.isFakeTimers()) await vi.advanceTimersByTimeAsync(1000)
    vi.useRealTimers()
    await call("POST", "/queue/resume")
  })

  it("answers a repeated Idempotency-Key with the first submission's jobs", async () => {
    const before = (await call("GET", "/queue")).data.size as number
    const first = await call("POST", "/jobs", job, { "Idempotency-Key": "press-1" })
    const again = await call("POST", "/jobs", job, { "Idempotency-Key": "press-1" })
    expect(again.data).toEqual(first.data)
    const other = await call("POST", "/jobs", job, { "Idempotency-Key": "press-2" })
    expect(other.data.job_id).not.toBe(first.data.job_id)
    expect((await call("GET", "/queue")).data.size).toBe(before + 2)
  })

  it("reorders mixed priorities without moving unlisted jobs", async () => {
    const ids: string[] = []
    try {
      for (const priority of [5, 5, 0, 5]) {
        const { data } = await call("POST", "/jobs", { ...job, priority })
        ids.push(data.job_id as string)
      }
      const [first, middle, low, last] = ids
      const response = await call("POST", "/queue/reorder", { order: [low, last, last, "missing", first] })
      expect(response.status).toBe(200)
      const { data } = await call("GET", "/queue/items")
      const listed = (data as { id: string }[]).map(({ id }) => id).filter((id) => ids.includes(id))
      expect(listed).toEqual([last, middle, first, low])
    } finally {
      await Promise.all(ids.map((id) => call("DELETE", `/jobs/${id}`)))
    }
  })

  it("returns 200 Job JSON when interrupting a queued or running job, 409 on idle skip, and 404 for unknown jobs", async () => {
    const queued = await call("POST", "/jobs", job)
    const queuedId = queued.data.job_id as string

    const idleSkip = await call("POST", `/jobs/${queuedId}/skip`)
    expect(idleSkip.status).toBe(409)
    expect(idleSkip.data).toMatchObject({ detail: "the job is not running" })

    const interruptedQueued = await call("POST", `/jobs/${queuedId}/interrupt`)
    expect(interruptedQueued.status).toBe(200)
    expect(interruptedQueued.data).toMatchObject({ id: queuedId, status: "cancelled" })
    const remaining = (await call("GET", "/queue/items")).data as { id: string }[]
    expect(remaining.some((item) => item.id === queuedId)).toBe(false)

    for (const [method, path] of [
      ["POST", "/jobs/no-such-job/interrupt"],
      ["POST", "/jobs/no-such-job/skip"],
      ["DELETE", "/jobs/no-such-job"],
    ] as const) {
      const missing = await call(method, path)
      expect(missing.status).toBe(404)
    }

    vi.useFakeTimers()
    await call("POST", "/interrupt", { clear_queue: true })
    await call("POST", "/queue/resume")
    const started = await call("POST", "/jobs", { tab: "txt2img", core: { prompt: "running job" }, scripts: { sampler: { steps: 6 } } })
    const runningId = started.data.job_id as string
    await vi.advanceTimersByTimeAsync(120)

    const interruptedRunning = await call("POST", `/jobs/${runningId}/interrupt`)
    expect(interruptedRunning.status).toBe(200)
    expect(interruptedRunning.data).toMatchObject({ id: runningId, status: "running" })

    await vi.advanceTimersByTimeAsync(500)
    const settled = await call("GET", `/jobs/${runningId}`)
    expect(settled.status).toBe(200)
    expect(settled.data).toMatchObject({ id: runningId, status: "interrupted" })
  })

  it("cancels a running job on DELETE /jobs/:id without removing it mid-run", async () => {
    vi.useFakeTimers()
    await call("POST", "/interrupt", { clear_queue: true })
    await call("POST", "/queue/resume")
    const started = await call("POST", "/jobs", { tab: "txt2img", core: { prompt: "delete running" }, scripts: { sampler: { steps: 6 } } })
    const runningId = started.data.job_id as string
    await vi.advanceTimersByTimeAsync(120)

    const deleted = await call("DELETE", `/jobs/${runningId}`)
    expect(deleted.status).toBe(204)

    const stillPresent = await call("GET", `/jobs/${runningId}`)
    expect(stillPresent.status).toBe(200)

    await vi.advanceTimersByTimeAsync(500)
    const settled = await call("GET", `/jobs/${runningId}`)
    expect(settled.status).toBe(200)
    expect(settled.data).toMatchObject({ id: runningId, status: "cancelled" })
  })
})
