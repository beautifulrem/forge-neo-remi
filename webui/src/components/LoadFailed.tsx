import type { ReactNode, Ref } from "react"
import { useTranslation } from "react-i18next"
import { ApiError } from "@/api/http"
import { useLoadFailure } from "@/api/load-failure"
import { Loader2 } from "@/components/icons"
import { Button } from "@/components/ui/button"
import { Skeleton } from "@/components/ui/skeleton"
import { useFocusAfterRetry } from "@/components/focus-after-retry"
import { errorText } from "@/features/errors/error-text"
import { cn } from "@/lib/utils"

/**
 * A list that could not load at all: what failed, and a retry (never an "empty" list). `message`
 * replaces the error's own text (e.g. an explanation of admin access); `children` follow the Retry
 * (another way out: the text on the web). While `retrying` (see `api/load-failure.ts`) the failure
 * stays and its Retry is busy; when the retry brings the data, the focus the failure held goes to
 * what replaces it (`focus-after-retry.ts`).
 */
export function LoadFailed({
  error,
  message,
  onRetry,
  retrying = false,
  className,
  children,
}: {
  error: unknown
  message?: string
  onRetry: () => void
  retrying?: boolean
  className?: string
  children?: ReactNode
}) {
  const { i18n } = useTranslation()
  const focusAfterRetry = useFocusAfterRetry<HTMLDivElement>(retrying)
  return (
    <div ref={focusAfterRetry} role="alert" aria-busy={retrying || undefined} className={cn("flex flex-wrap items-center gap-x-3 gap-y-1 py-3 text-sm", className)}>
      <span className="text-destructive">{message ?? errorText(error, {}, i18n.language)}</span>
      <RetryControl retrying={retrying} onRetry={onRetry} />
      {children}
    </div>
  )
}

/** Vertical stack of placeholder skeletons for loading lists. */
export function SkeletonRows({ count, rowClassName = "h-14 w-full", className }: { count: number; rowClassName?: string; className?: string }) {
  return (
    <div className={cn("flex flex-col gap-2", className)} aria-busy="true">
      {Array.from({ length: count }, (_, i) => (
        <Skeleton key={i} className={rowClassName} />
      ))}
    </div>
  )
}

type GuardedQuery = Parameters<typeof useLoadFailure>[0] & {
  isPending: boolean
  refetch: () => unknown
}

/** Renders `<LoadFailed>` on initial failure (or `notFoundFallback` on 404), `loading` while pending, `empty` when empty, or `children()` once ready. */
export function QueryState({
  query,
  loading,
  isLoading,
  isEmpty,
  empty,
  message,
  errorExtra,
  notFoundFallback,
  className,
  children,
}: {
  query: GuardedQuery
  loading: ReactNode
  isLoading?: boolean
  isEmpty?: boolean
  empty?: ReactNode
  message?: string | ((error: unknown) => string)
  errorExtra?: ReactNode
  notFoundFallback?: ReactNode
  className?: string
  children: () => ReactNode
}) {
  const failure = useLoadFailure(query)
  if (failure) {
    if (notFoundFallback !== undefined && failure.error instanceof ApiError && failure.error.status === 404) return notFoundFallback
    return (
      <LoadFailed
        error={failure.error}
        retrying={failure.retrying}
        message={typeof message === "function" ? message(failure.error) : message}
        onRetry={() => void query.refetch()}
        className={className}
      >
        {errorExtra}
      </LoadFailed>
    )
  }
  if (isLoading ?? query.isPending) return loading
  if (isEmpty && empty !== undefined) return empty
  return children()
}

/**
 * Retry for a load that failed (a page's, in its `PagePlaceholder`). While the retry runs it is
 * disabled but keeps the focus (`aria-disabled`), and a spinner takes its label's place at the
 * label's width; when the retry brings the data, the focus goes to what replaces it.
 */
export function RetryButton({ retrying = false, onRetry }: { retrying?: boolean; onRetry: () => void }) {
  const focusAfterRetry = useFocusAfterRetry<HTMLButtonElement>(retrying)
  return <RetryControl ref={focusAfterRetry} retrying={retrying} onRetry={onRetry} />
}

function RetryControl({ retrying, onRetry, ref }: { retrying: boolean; onRetry: () => void; ref?: Ref<HTMLButtonElement> }) {
  const { t } = useTranslation()
  return (
    <Button ref={ref} variant="outline" size="sm" className="relative" disabled={retrying} focusableWhenDisabled onClick={onRetry}>
      {/* transparent, not hidden: the label stays the button's name */}
      <span className={cn(retrying && "opacity-0")}>{t("Retry")}</span>
      {retrying ? <Loader2 className="absolute inset-0 m-auto animate-spin" aria-hidden /> : null}
    </Button>
  )
}
