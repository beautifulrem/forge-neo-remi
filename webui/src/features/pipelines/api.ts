/**
 * Query keys and cache helpers for Multi-Stage Linear Pipelines (`/api/v2/chains`),
 * backed by `@/api/endpoints`.
 */
import { queryOptions } from "@tanstack/react-query"
import { api } from "@/api/endpoints"
import { ApiError } from "@/api/http"
import { queryClient } from "@/api/queries"
import type { ChainListResponse, ChainTemplate, JobChain } from "./types"

export const chainKeys = {
  all: ["chains"] as const,
  list: ["chains", "list"] as const,
  templates: ["chains", "templates"] as const,
  run: (id: string) => ["chains", "run", id] as const,
}

/** Refetches the run list and templates (a run in view is kept current by `chain.updated`). */
export function refreshChains() {
  void queryClient.invalidateQueries({ queryKey: chainKeys.list })
  void queryClient.invalidateQueries({ queryKey: chainKeys.templates })
}

/** One run, kept current by `chain.updated` events (see {@link storeChainRun}). */
export const chainRunQuery = (id: string) =>
  queryOptions({
    queryKey: chainKeys.run(id),
    queryFn: ({ signal }) => api.chains.get(id, signal),
    staleTime: 5_000,
  })

/** Puts a chain the server returned (a mutation's answer or a `chain.updated` event) in the cache. */
export function storeChainRun(chain: JobChain) {
  // an HTTP answer can arrive after the events it raced (a stage that failed at once): keep the newer one
  const runKey = chainKeys.run(chain.id)
  if (typeof chain.updated_at !== "string" || chain.updated_at.length === 0) {
    void queryClient.invalidateQueries({ queryKey: runKey })
    return
  }
  const known = queryClient.getQueryData<JobChain>(runKey)
  if (known?.updated_at && known.updated_at > chain.updated_at) return
  queryClient.setQueryData(runKey, chain)
}

export async function listChains(signal?: AbortSignal): Promise<ChainListResponse> {
  try {
    const data = await api.chains.list({ limit: 25 }, signal)
    return {
      items: Array.isArray(data?.items) ? data.items : [],
      next_cursor: data?.next_cursor ?? null,
      total: typeof data?.total === "number" ? data.total : 0,
    }
  } catch (error) {
    if (error instanceof ApiError && error.status === 404) return { items: [], next_cursor: null, total: 0 }
    throw error // shown with a retry, not cached as "no runs yet"
  }
}

export async function listChainTemplates(signal?: AbortSignal): Promise<ChainTemplate[]> {
  try {
    const data = await api.chains.templates(signal)
    return Array.isArray(data?.items) ? data.items : []
  } catch (error) {
    if (error instanceof ApiError && error.status === 404) return []
    throw error
  }
}

export const chainsQuery = queryOptions({
  queryKey: chainKeys.list,
  queryFn: ({ signal }) => listChains(signal),
  staleTime: 10_000,
})

export const chainTemplatesQuery = queryOptions({
  queryKey: chainKeys.templates,
  queryFn: ({ signal }) => listChainTemplates(signal),
  staleTime: 30_000,
})
