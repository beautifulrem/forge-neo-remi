/** ErrorBoundary + Suspense wrapper for lazy dialogs, drawers, popovers, and decorators. */
import { type ReactNode, Suspense } from "react"
import { toast } from "sonner"
import { ErrorBoundary } from "@/components/ErrorBoundary"
import { renderFailureText } from "@/features/errors/error-text"
import { t } from "@/i18n"
import { retryFailedLoads } from "@/lib/retryable-lazy"

export function LazyBoundary({
  children,
  fallback = null,
  errorFallback = null,
  inline,
  resetKey,
  errorMessage,
  includeErrorDescription = false,
  retryAction,
  onError,
}: {
  children: ReactNode
  fallback?: ReactNode
  errorFallback?: ReactNode
  inline?: boolean
  resetKey?: unknown
  errorMessage?: string
  includeErrorDescription?: boolean
  retryAction?: () => void
  onError?: (error: Error) => void
}) {
  return (
    <ErrorBoundary
      inline={inline}
      fallback={inline ? undefined : errorFallback}
      resetKey={resetKey}
      onError={
        errorMessage || onError
          ? (error) => {
              onError?.(error)
              if (errorMessage) {
                toast.error(errorMessage, {
                  description: includeErrorDescription ? renderFailureText(error) : undefined,
                  ...(retryAction ? { action: { label: t("Retry"), onClick: retryAction } } : {}),
                })
                retryFailedLoads()
              }
            }
          : undefined
      }
    >
      <Suspense fallback={fallback}>{children}</Suspense>
    </ErrorBoundary>
  )
}
