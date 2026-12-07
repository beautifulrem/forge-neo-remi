/** Shared job submission path for tab forms (`txt2img`, `img2img`, `extras`). */
import { toast } from "sonner"
import { api } from "@/api/endpoints"
import { validationErrors } from "@/api/http"
import { useProgress } from "@/api/progress"
import type { FormTab, JobRequest, TabSchema } from "@/api/types"
import { errorText, toastInvalid } from "@/features/errors/error-text"
import { t } from "@/i18n"
import { getFormStore } from "@/ui/form-store"
import { flushPendingWrites } from "@/ui/pending-writes"
import { jobRequest, missingInputs } from "@/ui/tab"

export type SubmittedTabJob = {
  body: JobRequest
  jobIds: string[]
}

/** Applies server validation errors from `error` to `store` and toasts them; returns whether `error` was one. */
export function reportValidationError(store: ReturnType<typeof getFormStore>, error: unknown): boolean {
  const errors = validationErrors(error)
  if (!errors) return false
  store.getState().setErrors(errors)
  toastInvalid(errors, store.getState().index)
  return true
}

/**
 * Flushes pending uploads, builds a `JobRequest`, and validates required inputs.
 * Returns `null` when required fields are missing (errors already marked + toasted).
 */
export async function prepareTabRequest(tab: FormTab, schema: TabSchema): Promise<{ store: ReturnType<typeof getFormStore>; request: JobRequest } | null> {
  const store = getFormStore(tab)
  await flushPendingWrites(tab)
  const request = jobRequest(store, schema)
  const missing = missingInputs(schema, request)
  if (missing.length > 0) {
    store.getState().setErrors(missing)
    toastInvalid(missing, store.getState().index)
    return null
  }
  return { store, request }
}

/**
 * Flushes pending uploads, validates required inputs, queues the job, runs
 * `onCreated` before subscribing progress, and tracks each created job id.
 * Returns `null` when refused or when the request fails.
 */
export async function submitTabJob(
  tab: FormTab,
  schema: TabSchema,
  options?: {
    key?: string
    extra?: Partial<JobRequest>
    onCreated?: (result: SubmittedTabJob) => void
  },
): Promise<SubmittedTabJob | null> {
  const store = getFormStore(tab)
  try {
    const prepared = await prepareTabRequest(tab, schema)
    if (!prepared) return null
    const body = prepared.request
    const payload = options?.extra ? { ...body, ...options.extra } : body
    const created = await api.jobs.create(payload, options?.key)
    store.getState().clearErrors()
    const jobIds = created.job_ids?.length ? created.job_ids : [created.job_id]
    const result: SubmittedTabJob = { body, jobIds }
    options?.onCreated?.(result)
    for (const jobId of jobIds) useProgress.getState().track(jobId, tab)
    return result
  } catch (error) {
    if (!reportValidationError(store, error)) toast.error(t("Could not queue the job"), { description: errorText(error) })
    return null
  }
}
