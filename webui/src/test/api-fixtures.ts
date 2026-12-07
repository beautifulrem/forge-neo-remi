/** Complete API models for tests (the generated types require every field the server always sends). */
import { handleMockRequest } from "@/api/mock/server"
import type { components } from "@/api/gen/schema"
import type { Bootstrap, Job, JobDetail, JobOutput } from "@/api/types"
type JobCreated = components["schemas"]["JobCreated"]

/** Dispatches an `/api/v2${path}` request directly to the in-process mock server (`handleMockRequest`). */
export async function callMockApi(method: string, path: string, body?: unknown, headers?: Record<string, string>) {
  const init: RequestInit = { method, headers: { Accept: "application/json", ...headers } }
  if (body !== undefined) {
    init.headers = { Accept: "application/json", "Content-Type": "application/json", ...headers }
    init.body = JSON.stringify(body)
  }
  const response = await handleMockRequest(new Request(`http://localhost/api/v2${path}`, init))
  const data = response.status === 204 ? undefined : await response.json()
  return { status: response.status, data }
}

/** `POST /jobs` answer for one job. */
export const created = (id: string, seq = 1): JobCreated => ({ job_id: id, job_ids: [id], seq })

export const jobOf = (id: string, status: Job["status"], outputs: JobOutput[] = []): Job => ({
  id,
  seq: 1,
  tab: "txt2img",
  status,
  created_at: "2026-10-15T00:00:00Z",
  outputs,
  priority: 0,
  forever: false,
  starred: false,
  replayable: true,
  notes: [],
  warnings: [],
})

/** `GET /jobs/{id}`: a job with its request. */
export const jobDetail = (id: string, status: Job["status"], outputs: JobOutput[] = []): JobDetail => ({
  ...jobOf(id, status, outputs),
  core: {},
  scripts: {},
  layout_hash: "",
  schema_version: 1,
})

/** A bootstrap with only `options` set. */
export const bootstrapWith = (options: Record<string, unknown>): Bootstrap => ({
  version: "t",
  features: [],
  tabs: [],
  pages: [],
  locales: [],
  options,
  models: { text_encoders: [], modules: [] },
  not_ported: [],
  auth: { required: false, source_url: "https://example.org/remi" },
  queue: { size: 0, paused: false },
  user_assets: [],
})
