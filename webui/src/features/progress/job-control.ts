/**
 * Shared error handling for job control requests (interrupt, skip, cancel):
 * HTTP 404 is treated as benign (`alreadyGone`), while any other failure
 * triggers an optional rollback callback and a localized `sonner` error toast.
 */
import { toast } from "sonner"
import { alreadyGone } from "@/api/http"
import { errorText, type StatusTexts } from "@/features/errors/error-text"
import { t } from "@/i18n"

export type JobControlOptions = {
  /** Called when the request fails with a non-404 error. */
  onError?: (error: unknown) => void
  /** Checked at error time; return `false` to suppress duplicate toasts in a batch. */
  shouldToast?: () => boolean
  /** Status-specific text overrides passed to `errorText`. */
  texts?: StatusTexts
}

/**
 * Runs a job control request (`interrupt`, `skip`, or `remove`).
 * Returns `true` when the request succeeds or the job is already gone (HTTP 404),
 * and `false` on any other failure.
 */
export async function runJobControl(
  request: () => Promise<unknown>,
  failure: string,
  options?: JobControlOptions,
): Promise<boolean> {
  try {
    await request().catch(alreadyGone)
    return true
  } catch (error) {
    options?.onError?.(error)
    if (options?.shouldToast?.() ?? true) {
      toast.error(failure, {
        description: errorText(error, {
          409: t("The job changed meanwhile (it started or finished)."),
          ...options?.texts,
        }),
      })
    }
    return false
  }
}
