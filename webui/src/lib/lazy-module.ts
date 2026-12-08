/**
 * A module fetched on first intent instead of with the page; once loaded,
 * every subscriber re-renders with the module.
 */
import { useSyncExternalStore } from "react"
import { notifyLoadFailed } from "./retryable-lazy"

export type LazyModule<M> = {
  load: () => Promise<M>
  get: () => M | null
  subscribe: (listener: () => void) => () => void
  useModule: () => M | null
}

export function lazyModule<M>(importer: () => Promise<M>): LazyModule<M> {
  let loaded: M | null = null
  let loading: Promise<M> | null = null
  const listeners = new Set<() => void>()
  const subscribe = (listener: () => void) => {
    listeners.add(listener)
    return () => {
      listeners.delete(listener)
    }
  }
  const get = () => loaded
  const load = () => {
    loading ??= importer().then(
      (module) => {
        loaded = module
        for (const listener of listeners) listener()
        return module
      },
      (error: unknown) => {
        loading = null
        throw error
      },
    )
    return loading
  }
  return { load, get, subscribe, useModule: () => useSyncExternalStore(subscribe, get, get) }
}

/** Starts a fetch on intent; a failure is retried on the next intent instead of surfacing here. */
export function prefetch(module: LazyModule<unknown>): void {
  module.load().catch(() => {})
}

/** Fetches a module the user asked for; notifies chunk-reload and returns null on failure. */
export function loadForUse<M>(module: LazyModule<M>, onFailed?: () => void): Promise<M | null> {
  return module.load().catch(() => {
    notifyLoadFailed()
    onFailed?.()
    return null
  })
}
