/** Linear pipeline types, stage cache hashing/planner, Zustand draft store, and `/api/v2/chains` queries. */
import { queryOptions } from "@tanstack/react-query"
import { create } from "zustand"
import { api } from "@/api/endpoints"
import { ApiError } from "@/api/http"
import { keys, queryClient } from "@/api/queries"
import type {
  ChainListResponse as ApiChainListResponse, ChainPreviewResponse, ChainPreviewStage, ChainStatus, ChainTemplate,
  JobChain as ApiJobChain, StageKind, StageRun as ApiStageRun, StageSpec,
} from "@/api/types"

export type { ChainPreviewResponse, ChainPreviewStage, ChainStatus, ChainTemplate, StageKind, StageSpec }
export type StageRun = Omit<ApiStageRun, "name" | "enabled" | "tab" | "core" | "scripts" | "config"> & StageSpec
export type JobChain = Omit<ApiJobChain, "stages"> & { stages: StageRun[] }
export type ChainListResponse = Omit<ApiChainListResponse, "items"> & { items: JobChain[] }
export type PlannedStageCache = { decision: "cached" | "execute" | "skipped"; cached_outputs: string[] }

export const STAGE_KINDS: readonly StageKind[] = ["prompt_upsample", "generate", "refine", "finish"]
export const STAGE_META: Record<StageKind, { label: string; defaultTab?: "txt2img" | "img2img" | "extras" }> = {
  prompt_upsample: { label: "Prompt Upsample" },
  generate: { label: "Base Generate", defaultTab: "txt2img" },
  refine: { label: "Refine / Inpaint", defaultTab: "img2img" },
  finish: { label: "Finish / Upscale / PiD", defaultTab: "extras" },
}

export function defaultStage(kind: StageKind): StageSpec {
  if (kind === "prompt_upsample") return { kind, name: "Prompt Upsample", enabled: true, config: { mode: "auto", model_family: "auto" }, core: { prompt: "" } }
  if (kind === "generate") return { kind, name: "Base Generate", enabled: true, tab: "txt2img", core: { prompt: "", cfg_scale: 5, width: 1024, height: 1024 }, scripts: { sampler: { steps: 28, sampler_name: "Euler a" } } }
  if (kind === "refine") return { kind, name: "Refine / Inpaint", enabled: true, tab: "img2img", core: { denoising_strength: 0.35 }, scripts: { sampler: { steps: 20 } } }
  return { kind, name: "Finish / Upscale / PiD", enabled: true, tab: "extras", core: { upscaling_resize: 2, upscaler_1: "R-ESRGAN 4x+" } }
}

export const STARTER_PIPELINES: { id: string; name: string; stages: StageSpec[] }[] = [
  { id: "starter-gen-refine-finish", name: "Generate → Refine → Upscale", stages: [defaultStage("generate"), defaultStage("refine"), defaultStage("finish")] },
  { id: "starter-pup-full", name: "PUP → Generate → Refine → Finish", stages: [defaultStage("prompt_upsample"), defaultStage("generate"), defaultStage("refine"), defaultStage("finish")] },
  { id: "starter-gen-upscale", name: "Generate → Upscale", stages: [defaultStage("generate"), defaultStage("finish")] },
]

function canonicalJson(v: unknown): string {
  if (v === null || typeof v !== "object") return JSON.stringify(v)
  if (Array.isArray(v)) return `[${v.map(canonicalJson).join(",")}]`
  const entries = Object.entries(v as Record<string, unknown>).filter(([, val]) => val !== undefined).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
  return `{${entries.map(([k, val]) => `${JSON.stringify(k)}:${canonicalJson(val)}`).join(",")}}`
}

function fnvHash(input: string): string {
  let h1 = 0x811c9dc5
  let h2 = 0x01000193
  for (let i = 0; i < input.length; i++) {
    const code = input.charCodeAt(i)
    h1 = Math.imul(h1 ^ code, 0x01000193)
    h2 = Math.imul(h2 ^ (code + i), 0x85ebca6b)
  }
  return `${(h1 >>> 0).toString(16).padStart(8, "0")}${(h2 >>> 0).toString(16).padStart(8, "0")}`
}

export function computeStageHashes(stages: readonly StageSpec[], modelFingerprint = ""): string[] {
  let upstream = modelFingerprint
  return stages.map((stage) => {
    const hash = fnvHash(canonicalJson({ upstream, kind: stage.kind, tab: stage.tab ?? STAGE_META[stage.kind].defaultTab ?? null, core: stage.core ?? {}, scripts: stage.scripts ?? {}, config: stage.config ?? {} }))
    if (stage.enabled !== false) upstream = hash
    return hash
  })
}

/** The server plan counts only when it describes exactly these stages — a stale
 * or partial preview (wrong length, reordered, a toggle it missed) is an estimate. */
export function serverPlanMatches(stages: readonly StageSpec[], preview: readonly ChainPreviewStage[]): boolean {
  return preview.length === stages.length && stages.every((stage, i) => {
    const srv = preview[i]!
    return srv.index === i && srv.kind === stage.kind && srv.enabled === (stage.enabled !== false)
  })
}

export function planPipelineCache(
  stages: readonly StageSpec[],
  options: { previousRun?: JobChain | null; serverPreview?: readonly ChainPreviewStage[] | null; forceFromStage?: number | null } = {},
): PlannedStageCache[] {
  const hashes = computeStageHashes(stages)
  const prevByHash = new Map<string, string[]>()
  if (options.previousRun) {
    const prevHashes = computeStageHashes(options.previousRun.stages)
    options.previousRun.stages.forEach((run, i) => {
      if (run.status === "completed" || run.status === "cached") prevByHash.set(prevHashes[i]!, run.output_file_ids ?? [])
    })
  }
  let invalidated = false
  return stages.map((stage, i) => {
    if (stage.enabled === false) return { decision: "skipped", cached_outputs: [] }
    // a rerun-from-stage choice forces this stage (and anything downstream of it)
    if (options.forceFromStage != null && i >= options.forceFromStage) {
      invalidated = true
      return { decision: "execute", cached_outputs: [] }
    }
    const srv = options.serverPreview?.[i]
    const outputs = srv ? (srv.kind === stage.kind && srv.cache_hit ? srv.cached_outputs : undefined) : prevByHash.get(hashes[i]!)
    const cached = !invalidated && outputs !== undefined
    if (!cached) invalidated = true
    return { decision: cached ? "cached" : "execute", cached_outputs: outputs ?? [] }
  })
}

export function firstExecuteStage(plan: readonly PlannedStageCache[]): number | null {
  const i = plan.findIndex((s) => s.decision === "execute")
  return i < 0 ? null : i
}

// ── Draft store & stable stage keys ──────────────────────────────────────────

type Update<T> = T | ((prev: T) => T)
export const usePipelineDraft = create<{
  name: string | null; stages: StageSpec[]; activeRunId: string | null
  setName: (name: string) => void; setStages: (update: Update<StageSpec[]>) => void; setActiveRunId: (id: string | null) => void
}>()((set) => ({
  name: null,
  stages: STARTER_PIPELINES[0]!.stages.map((s) => structuredClone(s)),
  activeRunId: null,
  setName: (name) => set({ name }),
  setStages: (update) => set((s) => ({ stages: typeof update === "function" ? update(s.stages) : update })),
  setActiveRunId: (activeRunId) => set({ activeRunId }),
}))

const stageKeys = new WeakMap<StageSpec, number>()
let lastStageKey = 0
export function stageKey(stage: StageSpec): number {
  let k = stageKeys.get(stage)
  if (k === undefined) stageKeys.set(stage, (k = ++lastStageKey))
  return k
}
export function keepStageKey(stage: StageSpec, next: StageSpec): StageSpec {
  stageKeys.set(next, stageKey(stage))
  return next
}

// ── `/api/v2/chains` queries ─────────────────────────────────────────────────

const chainKeys = { list: [...keys.chains, "list"] as const, templates: [...keys.chains, "templates"] as const, run: (id: string) => [...keys.chains, "run", id] as const }

export function refreshChains() {
  void queryClient.invalidateQueries({ queryKey: chainKeys.list })
  void queryClient.invalidateQueries({ queryKey: chainKeys.templates })
}

export const chainRunQuery = (id: string) => queryOptions({ queryKey: chainKeys.run(id), queryFn: ({ signal }) => api.chains.get(id, signal), staleTime: 5_000 })

export function storeChainRun(chain: JobChain) {
  const runKey = chainKeys.run(chain.id)
  if (typeof chain.updated_at !== "string" || !chain.updated_at) return void queryClient.invalidateQueries({ queryKey: runKey })
  const known = queryClient.getQueryData<JobChain>(runKey)
  if (known?.updated_at && known.updated_at > chain.updated_at) return
  queryClient.setQueryData(runKey, chain)
}

export const chainsQuery = queryOptions({
  queryKey: chainKeys.list,
  queryFn: async ({ signal }): Promise<ChainListResponse> => {
    try {
      const d = await api.chains.list({ limit: 25 }, signal)
      return { items: Array.isArray(d?.items) ? d.items : [], next_cursor: d?.next_cursor ?? null, total: typeof d?.total === "number" ? d.total : 0 }
    } catch (err) {
      if (err instanceof ApiError && err.status === 404) return { items: [], next_cursor: null, total: 0 }
      throw err
    }
  },
  staleTime: 10_000,
})

export const chainTemplatesQuery = queryOptions({
  queryKey: chainKeys.templates,
  queryFn: async ({ signal }): Promise<ChainTemplate[]> => {
    try {
      const d = await api.chains.templates(signal)
      return Array.isArray(d?.items) ? d.items : []
    } catch (err) {
      if (err instanceof ApiError && err.status === 404) return []
      throw err
    }
  },
  staleTime: 30_000,
})
