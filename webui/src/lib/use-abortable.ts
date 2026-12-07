/** Abort-safe async action hook: cancels in-flight requests on re-run, unmount, or when inactive. */
import { useEffect, useRef, useState } from "react"

export function useAbortable<TResult>(active = true) {
  const [busy, setBusy] = useState(false)
  const [failed, setFailed] = useState<{ error: unknown } | null>(null)
  const request = useRef<AbortController | null>(null)

  useEffect(() => {
    if (!active) request.current?.abort()
  }, [active])
  useEffect(() => () => request.current?.abort(), [])

  const run = async (fn: (signal: AbortSignal) => Promise<TResult>, onSuccess: (result: TResult) => void) => {
    if (busy) return
    setBusy(true)
    setFailed(null)
    request.current?.abort()
    const controller = new AbortController()
    request.current = controller
    try {
      const result = await fn(controller.signal)
      if (!controller.signal.aborted) onSuccess(result)
    } catch (error) {
      if (!controller.signal.aborted) setFailed({ error })
    } finally {
      if (request.current === controller) {
        request.current = null
        setBusy(false)
      }
    }
  }

  return { busy, failed, clearError: () => setFailed(null), run }
}
