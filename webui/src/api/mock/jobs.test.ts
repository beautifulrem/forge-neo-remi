/** Job submission and queue contracts in the mock API. */
import { afterEach, beforeEach, describe, expect, it } from "vitest"
import { callMockApi as call } from "@/test/api-fixtures"

const job = { tab: "txt2img", core: { prompt: "a cat" }, scripts: {} }

describe("mock jobs", () => {
  beforeEach(() => call("POST", "/queue/pause"))
  afterEach(() => call("POST", "/queue/resume"))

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
})
