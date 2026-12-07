/** Mutation hook with standardized success/error toast reporting and optional status-text overrides. */
import { useMutation } from "@tanstack/react-query"
import { toast } from "sonner"
import { errorText, type StatusTexts } from "@/features/errors/error-text"

export type ActionMutationOptions<TData, TVars = void> = {
  mutationFn: (vars: TVars) => Promise<TData>
  onSuccess?: (data: TData, vars: TVars) => void
  onSettled?: (data: TData | undefined, error: unknown, vars: TVars) => void
  onError?: (error: unknown, vars: TVars) => void
  /** Success toast title (or callback returning a title / void to skip). */
  success?: string | ((data: TData, vars: TVars) => string | undefined | void)
  /** Error toast title (or callback returning a title). */
  error: string | ((error: unknown, vars: TVars) => string)
  errorMap?: StatusTexts
  /** Custom error description formatter (defaults to `errorText(err, errorMap)`). */
  formatError?: (error: unknown, vars: TVars) => string
}

export function useActionMutation<TData, TVars = void>({
  mutationFn,
  onSuccess,
  onSettled,
  onError,
  success,
  error: errorTitle,
  errorMap,
  formatError,
}: ActionMutationOptions<TData, TVars>) {
  return useMutation({
    mutationFn,
    onSuccess: (data, vars) => {
      onSuccess?.(data, vars)
      const msg = typeof success === "function" ? success(data, vars) : success
      if (msg) toast.success(msg)
    },
    onError: (err, vars) => {
      const title = typeof errorTitle === "function" ? errorTitle(err, vars) : errorTitle
      const description = formatError ? formatError(err, vars) : errorText(err, errorMap)
      toast.error(title, { description })
      onError?.(err, vars)
    },
    onSettled,
  })
}
