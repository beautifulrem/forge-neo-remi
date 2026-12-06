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
    // Pending image/layer uploads go out before checking required inputs or queuing.
    await flushPendingWrites(tab)
    const body = jobRequest(store, schema)
    const missing = missingInputs(schema, body)
    if (missing.length > 0) {
      store.getState().setErrors(missing)
      toastInvalid(missing, store.getState().index)
      return null
    }
    const payload = options?.extra ? { ...body, ...options.extra } : body
    const created = await api.jobs.create(payload, options?.key)
    store.getState().clearErrors()
    const jobIds = created.job_ids?.length ? created.job_ids : [created.job_id]
    const result: SubmittedTabJob = { body, jobIds }
    options?.onCreated?.(result)
    for (const jobId of jobIds) useProgress.getState().track(jobId, tab)
    return result
  } catch (error) {
    const errors = validationErrors(error)
    if (errors) {
      store.getState().setErrors(errors)
      toastInvalid(errors, store.getState().index)
    } else {
      toast.error(t("Could not queue the job"), { description: errorText(error) })
    }
    return null
  }
}
