/**
 * Deterministic client-side stage hashing & cache-hit planner for the linear
 * pipeline builder. Mirrors content-addressed upstream chaining: changing any
 * stage's inputs or parameters invalidates that stage and all enabled stages
 * downstream of it, while unchanged upstream stages keep their cached outputs.
 */
import type { ChainPreviewStage, JobChain, StageKind, StageSpec } from "./types"

export const STAGE_KINDS: readonly StageKind[] = ["prompt_upsample", "generate", "refine", "finish"]

export const STAGE_META: Record<StageKind, { label: string; defaultTab?: "txt2img" | "img2img" | "extras" }> = {
  prompt_upsample: { label: "Prompt Upsample" },
  generate: { label: "Base Generate", defaultTab: "txt2img" },
  refine: { label: "Refine / Inpaint", defaultTab: "img2img" },
  finish: { label: "Finish / Upscale / PiD", defaultTab: "extras" },
}

/** Creates a sensible default StageSpec for a given stage kind. */
export function defaultStage(kind: StageKind): StageSpec {
  switch (kind) {
    case "prompt_upsample":
      return {
        kind,
        name: "Prompt Upsample",
        enabled: true,
        config: { mode: "auto", model_family: "auto" },
        core: { prompt: "" },
      }
    case "generate":
      return {
        kind,
        name: "Base Generate",
        enabled: true,
        tab: "txt2img",
        core: { prompt: "", cfg_scale: 5, width: 1024, height: 1024 },
        scripts: { sampler: { steps: 28, sampler_name: "Euler a" } },
      }
    case "refine":
      return {
        kind,
        name: "Refine / Inpaint",
        enabled: true,
        tab: "img2img",
        core: { denoising_strength: 0.35 },
        scripts: { sampler: { steps: 20 } },
      }
    case "finish":
      return {
        kind,
        name: "Finish / Upscale / PiD",
        enabled: true,
        tab: "extras",
        core: { upscaling_resize: 2, upscaler_1: "R-ESRGAN 4x+" },
      }
  }
}

/** Built-in starter stage sequences (2–4 stages). */
export const STARTER_PIPELINES: { id: string; name: string; stages: StageSpec[] }[] = [
  {
    id: "starter-gen-refine-finish",
    name: "Generate → Refine → Upscale",
    stages: [defaultStage("generate"), defaultStage("refine"), defaultStage("finish")],
  },
  {
    id: "starter-pup-full",
    name: "PUP → Generate → Refine → Finish",
    stages: [defaultStage("prompt_upsample"), defaultStage("generate"), defaultStage("refine"), defaultStage("finish")],
  },
  {
    id: "starter-gen-upscale",
    name: "Generate → Upscale",
    stages: [defaultStage("generate"), defaultStage("finish")],
  },
]

/** Stable canonical JSON serializer (sorted object keys) for deterministic hashing. */
function canonicalJson(value: unknown): string {
  if (value === null || typeof value !== "object") return JSON.stringify(value)
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(",")}]`
  const entries = Object.entries(value as Record<string, unknown>)
    .filter(([, v]) => v !== undefined)
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
  return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${canonicalJson(v)}`).join(",")}}`
}

/** Fast deterministic 16-digit hex digest (browser-safe, synchronous). */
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

/**
 * Computes chained deterministic stage hashes across an ordered list of stages,
 * incorporating each previous enabled stage's hash so any upstream tweak
 * automatically invalidates downstream stages.
 */
export function computeStageHashes(stages: readonly StageSpec[], modelFingerprint = ""): string[] {
  const hashes: string[] = []
  let upstream = modelFingerprint
  for (let i = 0; i < stages.length; i++) {
    const stage = stages[i]!
    const enabled = stage.enabled !== false
    const payload = canonicalJson({
      upstream,
      kind: stage.kind,
      tab: stage.tab ?? STAGE_META[stage.kind].defaultTab ?? null,
      core: stage.core ?? {},
      scripts: stage.scripts ?? {},
      config: stage.config ?? {},
    })
    const hash = fnvHash(payload)
    hashes.push(hash)
    if (enabled) upstream = hash
  }
  return hashes
}

export type PlannedStageCache = {
  decision: "cached" | "execute" | "skipped"
  cached_outputs: string[]
}

/** Estimates cache reuse from the previous run until the server's plan arrives. */
export function planPipelineCache(
  stages: readonly StageSpec[],
  options: {
    previousRun?: JobChain | null
    serverPreview?: readonly ChainPreviewStage[] | null
  } = {},
): PlannedStageCache[] {
  const hashes = computeStageHashes(stages)
  const prevByHash = new Map<string, string[]>()

  if (options.previousRun) {
    // Re-hash the previous run with the same client function, not the server's SHA-256.
    const prevHashes = computeStageHashes(options.previousRun.stages)
    options.previousRun.stages.forEach((run, index) => {
      if (run.status === "completed" || run.status === "cached") {
        prevByHash.set(prevHashes[index]!, run.output_file_ids ?? [])
      }
    })
  }

  let upstreamInvalidated = false
  return stages.map((stage, index) => {
    if (stage.enabled === false) return { decision: "skipped", cached_outputs: [] }

    const serverStage = options.serverPreview?.[index]
    // The server can account for random seeds, the loaded model and deleted outputs.
    const outputs = serverStage
      ? (serverStage.kind === stage.kind && serverStage.cache_hit ? serverStage.cached_outputs : undefined)
      : prevByHash.get(hashes[index]!)
    const cached = !upstreamInvalidated && outputs !== undefined
    if (!cached) upstreamInvalidated = true

    return { decision: cached ? "cached" : "execute", cached_outputs: outputs ?? [] }
  })
}

/** First enabled stage index that will execute (0-based), or `null` if every enabled stage hits cache. */
export function firstExecuteStage(plan: readonly PlannedStageCache[]): number | null {
  const index = plan.findIndex((stage) => stage.decision === "execute")
  return index < 0 ? null : index
}
