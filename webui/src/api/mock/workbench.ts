/** Stateful mock handlers for Recipes, Chains, Boards, Lineage, Compare, Diagnostics, Workers, PUP, and Rules. */
import { diffInfotext } from "@/features/compare/param-diff"
import { computeStageHashes, STAGE_META } from "@/features/pipelines/cache-hash"
import type { ChainTemplate, JobChain, Recipe, StageRun, StageSpec } from "../types"
import { mockAdviceFor, mockCapabilitiesForPreset, normalizeMockPreset } from "./capabilities"
import { bootstrap } from "./fixtures"
import { findLibraryItem } from "./library"
import { findOr404, idempotent, MockHttpError, type MockRoute, paginate, refused, removeOr404, route } from "./router"
import { conflictPatch, infotextParamsToPatch } from "./server"
import { broadcast } from "./socket"

type Values = Record<string, unknown>

const CAPABILITY_LABELS: Record<string, string> = {
  anima_hooks: "Anima engine hooks", multi_reference: "Multi-reference conditioning", rgba_output: "Native RGBA output",
  control_blocks: "DiT Control Blocks", structured_layout: "Structured Layout", distilled_cfg1: "Distilled CFG 1",
  prefix_kv_cache: "Prefix KV Cache", per_block_compile: "Per-block torch.compile", spectrum: "Spectrum forecasting", video: "Video generation",
}

const SEED_TIME = "2026-11-20T10:00:00.000Z"

// ---------------------------------------------------------------- recipes

let recipeSeq = 0
let recipes: Recipe[] = []

function makeRecipe(id: string, b: Partial<Recipe>, now = new Date().toISOString()): Recipe {
  return {
    id,
    name: String(b.name ?? "").trim(),
    description: String(b.description ?? ""),
    model_family: String(b.model_family ?? ""),
    capabilities: Array.isArray(b.capabilities) ? b.capabilities.map(String) : [],
    tab: b.tab ?? "txt2img",
    core_patch: b.core_patch ?? {},
    scripts_patch: b.scripts_patch ?? {},
    tags: Array.isArray(b.tags) ? b.tags.map(String) : [],
    created_at: b.created_at ?? now,
    updated_at: now,
  }
}

const seedRecipes = (): Recipe[] => [
  makeRecipe("recipe-anima-balanced", { name: "Anima 2B · Balanced Illustration", description: "ER SDE 30 steps, CFG 4.0, crisp anime lighting preset", model_family: "anima", capabilities: ["anima_hooks"], core_patch: { cfg_scale: 4, width: 1024, height: 1024 }, scripts_patch: { sampler: { sampler_name: "ER SDE", steps: 30, scheduler: "Automatic" } }, tags: ["anima", "illustration"] }, SEED_TIME),
  makeRecipe("recipe-qwen21-turbo", { name: "Qwen-Image-2.1 · Turbo 8-Step RGBA", description: "Fast distilled 8-step setup with CFG 1.0 for transparent cutouts", model_family: "qwen21", capabilities: ["distilled_cfg1", "rgba_output", "multi_reference"], core_patch: { cfg_scale: 1, width: 1024, height: 1024 }, scripts_patch: { sampler: { sampler_name: "Euler", steps: 8, scheduler: "Simple" } }, tags: ["turbo", "rgba"] }, SEED_TIME),
  makeRecipe("recipe-flux3-inpaint", { name: "FLUX.3 Klein · Detail Refine", description: "Low-denoise img2img polish pass for faces and hands", model_family: "flux3", capabilities: ["multi_reference"], tab: "img2img", core_patch: { cfg_scale: 2.5, denoising_strength: 0.35 }, scripts_patch: { sampler: { sampler_name: "Euler", steps: 20, scheduler: "Simple" } }, tags: ["refine", "flux3"] }, SEED_TIME),
]

function requireRecipeName(raw: unknown, excludeId?: string): string {
  const name = String(raw ?? "").trim()
  if (!name) throw refused(422, "recipe name is required")
  if (recipes.some((r) => r.name === name && r.id !== excludeId)) throw refused(409, "a recipe named {{name}} already exists", { name: `'${name}'` })
  return name
}

// ---------------------------------------------------------------- chains

let chainSeq = 0
let templateSeq = 0
let chains: JobChain[] = []
let templates: ChainTemplate[] = []
const stageCache = new Map<string, { outputs: string[]; prompt: string | null; infotext: string | null }>()
const keyedChains = new Map<string, JobChain>()

// A random-seed stage can only be reused by the run that drew it (the server's
// salt+chain_id semantics); a fixed-seed or non-seeded stage hashes globally.
const SEEDED_TABS = new Set(["txt2img", "img2img"])
const isRandom = (v: unknown) => v === undefined || v === null || Number(v) === -1
function usesRandomSeed(spec: StageSpec): boolean {
  if (!SEEDED_TABS.has(String(spec.tab ?? ""))) return false
  const seed = (spec.scripts?.seed ?? {}) as { seed?: unknown; subseed?: unknown; subseed_strength?: unknown }
  if (isRandom(seed.seed ?? spec.core?.seed)) return true
  return Number(seed.subseed_strength ?? 0) > 0 && isRandom(seed.subseed)
}
const cacheScope = (spec: StageSpec, chainId: string | null) => (usesRandomSeed(spec) ? `chain:${chainId ?? "?"}` : "shared")

function planStages(specs: readonly StageSpec[], opts: { modelFingerprint?: string; chainId?: string | null; fromStage?: number | null; forceStages?: readonly number[] } = {}) {
  const fp = opts.modelFingerprint ?? String(bootstrap.options.sd_model_checkpoint ?? "")
  const hashes = computeStageHashes(specs, fp)
  const forced = new Set(opts.forceStages ?? [])
  const fromStage = opts.fromStage ?? null
  const chainId = opts.chainId ?? null
  let invalidated = false
  return specs.map((spec, index) => {
    const enabled = spec.enabled !== false
    const hash = hashes[index]!
    const name = spec.name?.trim() || STAGE_META[spec.kind].label
    const mustRun = invalidated || forced.has(index) || (fromStage !== null && index >= fromStage)
    const scope = cacheScope(spec, chainId)
    const hit = enabled && !mustRun ? stageCache.get(`${scope}:${hash}`) : undefined
    if (enabled && !hit) invalidated = true
    return { spec, index, enabled, hash, name, hit, scope }
  })
}

function executeMockStages(specs: readonly StageSpec[], opts: { modelFingerprint?: string; chainId?: string | null; fromStage?: number | null; forceStages?: readonly number[] } = {}): StageRun[] {
  const now = new Date().toISOString()
  return planStages(specs, opts).map(({ spec, index, enabled, hash, name, hit, scope }) => {
    const base = {
      ...spec, index, name, enabled, tab: spec.tab || STAGE_META[spec.kind].defaultTab || "txt2img",
      core: spec.core ?? {}, scripts: spec.scripts ?? {}, config: spec.config ?? {}, stage_hash: hash, error: null, started_at: now, finished_at: now,
    }
    if (!enabled) return { ...base, status: "skipped", cached: false, job_id: null, output_file_ids: [], output_prompt: null, infotext: null }
    if (hit) return { ...base, status: "cached", cached: true, job_id: null, output_file_ids: [...hit.outputs], output_prompt: hit.prompt, infotext: hit.infotext }
    const hue = (index * 73 + chainSeq * 31) % 360
    const isPup = spec.kind === "prompt_upsample"
    const outputs = isPup ? [] : [`mock-chain-${chainSeq}-${index}-${hue}`]
    const outputPrompt = isPup ? `Expanded detailed composition: ${String(spec.core?.prompt ?? "luminous editorial scene")}` : null
    const infotext = isPup ? null : `${String(spec.core?.prompt ?? "pipeline stage")}\nSteps: ${String(spec.scripts?.sampler?.steps ?? 20)}, Sampler: Euler a, CFG scale: ${String(spec.core?.cfg_scale ?? 5)}, Seed: ${1000 + index}`
    stageCache.set(`${scope}:${hash}`, { outputs, prompt: outputPrompt, infotext })
    return { ...base, status: "completed", cached: false, job_id: `job-chain-${chainSeq}-${index}`, output_file_ids: outputs, output_prompt: outputPrompt, infotext }
  })
}

// ---------------------------------------------------------------- boards

export type MockBoard = { id: string; name: string; description: string; color: string | null; file_ids: string[]; created_at: string; updated_at: string }

let boardSeq = 0
let boardStoreVersion = 0
let boards: MockBoard[] = []

const seedBoards = (): MockBoard[] => [
  { id: "board-characters", name: "Character references", description: "Key poses and expressions for multi-reference runs", color: null, file_ids: ["mock-lib0-0", "mock-lib1-37", "mock-lib2-74"], created_at: SEED_TIME, updated_at: SEED_TIME },
  { id: "board-finals", name: "Approved finals", description: "Curated outputs ready for upscale", color: null, file_ids: ["mock-lib3-111", "mock-lib4-148"], created_at: SEED_TIME, updated_at: SEED_TIME },
]

const boardResponse = ({ file_ids, ...rest }: MockBoard) => ({ ...rest, item_count: file_ids.length, cover_file_id: file_ids[0] ?? null })
export const mockBoardsVersion = () => boardStoreVersion
export const mockBoardItemIds = (boardId: string) => new Set(boards.find((b) => b.id === boardId)?.file_ids ?? [])

function requireBoardName(raw: unknown, excludeId?: string): string {
  const name = String(raw ?? "").trim()
  if (!name) throw new MockHttpError(422, { errors: [{ owner: null, param: "name", message: "board name is required" }] })
  if (boards.some((b) => b.id !== excludeId && b.name.toLowerCase() === name.toLowerCase())) throw new MockHttpError(409, { detail: `board ${name} already exists` })
  return name
}

function mutateBoardItems(id: string, nextIds: (cur: string[]) => string[]) {
  const found = findOr404(boards, (b) => b.id === id, `no board ${id}`)
  found.file_ids = nextIds(found.file_ids)
  found.updated_at = new Date().toISOString()
  boardStoreVersion++
  return { board_id: id, count: found.file_ids.length }
}

// ---------------------------------------------------------------- workers & diagnostics

type MockWorker = {
  worker_id: string; pid: number | null; state: string; backend: string; device: string; gpu_name: string | null
  vram_total_mb: number | null; vram_free_mb: number | null; loaded_model: string | null; supported_families: string[]
  quant_formats: string[]; current_job_id: string | null; jobs_completed: number; jobs_failed: number; restarts: number
  uptime_s: number; last_heartbeat: string
}

let workers: MockWorker[] = []
const seedWorkers = (): MockWorker[] => [{
  worker_id: "worker-0", pid: 48210, state: "idle", backend: "forge-pytorch", device: "mps:0", gpu_name: "Apple Silicon Unified GPU",
  vram_total_mb: 32768, vram_free_mb: 24120, loaded_model: "animagine-xl-4.0.safetensors [a1b2c3]",
  supported_families: ["anima", "flux3", "qwen21", "moss", "zimage", "xl"], quant_formats: ["bf16", "fp8", "int8_convrot", "gguf"],
  current_job_id: null, jobs_completed: 14, jobs_failed: 0, restarts: 0, uptime_s: 1940.5, last_heartbeat: new Date().toISOString(),
}]

const MOCK_MLX = { available: false, platform_supported: true, mlx_version: null, mflux_version: null, unified_memory_mb: 32768, supported_families: ["flux"], reason: "Optional mflux sidecar not installed" }

const PRERELEASE = "1.1.0-rc.20261126+build.0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
const SPECTRUM_WARN = "Spectrum cache bypassed: incompatible with active CFG-distilled 1-step schedule"
const PRERELEASE_MSG = `requires Remi ${PRERELEASE} or newer; this is Remi 1.0.0`

const diagItem = (name: string, extra: Record<string, unknown> = {}) => ({
  name, enabled: true, builtin: true, health: "healthy", load_time_ms: 8.4,
  hook_warnings: 0, hook_errors: 0, action_errors: 0, action_timeouts: 0, last_error: null, last_error_at: null, recent_errors: [],
  manifest_status: "valid", manifest: null, manifest_errors: [], manifest_warnings: [], disabled_scripts: [], ...extra,
})

const MOCK_DIAGNOSTICS = {
  api_version: "1.0", schema_version: 1,
  summary: { total: 5, healthy: 3, degraded: 1, error: 0, disabled: 1, with_manifest: 4 },
  items: [
    diagItem("sd_forge_image_stitch", { manifest: { api_version: "1.0", min_remi_version: "1.0.0", requires_capabilities: ["multi_reference"], requires_widgets: ["image-list"], license: "MIT", homepage: "https://github.com/forge-neo/remi" } }),
    diagItem("sd_forge_anima_dave", { load_time_ms: 14.2, manifest: { api_version: "1.0", requires_capabilities: ["anima_hooks"], requires_widgets: [], license: "Apache-2.0" } }),
    diagItem("sd_forge_spectrum", { health: "degraded", load_time_ms: 21.7, hook_warnings: 2, last_error: SPECTRUM_WARN, last_error_at: "2026-11-20T10:15:00.000Z", recent_errors: [{ kind: "hook_warning", message: SPECTRUM_WARN, timestamp: "2026-11-20T10:15:00.000Z" }], manifest: { api_version: "1.0", requires_capabilities: ["spectrum"], requires_widgets: [], license: "MIT" } }),
    diagItem("sd_webui_nightly_tools", { builtin: false, load_time_ms: 6.3, manifest_status: "incompatible", manifest: { api_version: "1.0", min_remi_version: PRERELEASE, requires_capabilities: [], requires_widgets: [], license: "MIT" }, manifest_errors: [PRERELEASE_MSG], manifest_error_details: [{ message: PRERELEASE_MSG, template: "requires Remi {{required}} or newer; this is Remi {{running}}", params: { required: PRERELEASE, running: "1.0.0" } }] }),
    diagItem("legacy_gradio_plugin", { enabled: false, builtin: false, health: "disabled", load_time_ms: 1.1, manifest_status: "missing", disabled_scripts: [{ kind: "script", id: "legacy", title: "legacy.py", tab: null, reason: "declares ui() instead of params()" }] }),
  ],
}

export function resetMockWorkbench() {
  recipeSeq = 0; recipes = seedRecipes()
  chainSeq = 0; templateSeq = 0; stageCache.clear(); keyedChains.clear(); templates = []; chains = []
  boardSeq = 0; boardStoreVersion++; boards = seedBoards()
  workers = seedWorkers()
}
resetMockWorkbench()

// ---------------------------------------------------------------- lineage, compare & PUP

function lineageNodeFor(fileId: string, relation: string, depth: number) {
  const item = findLibraryItem(fileId)
  if (!item) return null
  return {
    file_id: item.id, relation, depth, job_id: item.job_id ?? `job-${item.id}`, chain_id: null, stage_index: null,
    name: item.name, width: item.width, height: item.height, tab: item.tab ?? item.category ?? "txt2img", model: item.model ?? null, created_at: item.created_at, exists: true,
  }
}

export function coerceCompareScalar(value: string | null): string | number | boolean | null {
  if (value === null) return null
  const text = value.trim()
  const low = text.toLowerCase()
  if (low === "true" || low === "false") return low === "true"
  if (text !== "") {
    const numVal = Number(text)
    if (Number.isFinite(numVal)) return numVal
  }
  return value
}

function buildAdoptPatch(raw: Record<string, string>) {
  const { core, scripts } = infotextParamsToPatch(raw)
  return { core, scripts, raw_params: raw }
}

function mockUpsampleResponse(body: Values) {
  const rawPrompt = String(body.prompt ?? "")
  if (!rawPrompt.trim()) throw new MockHttpError(422, { errors: [{ owner: null, param: "prompt", message: "describe the image first" }] })
  const reqFamily = String(body.model_family ?? "auto").toLowerCase()
  const family = reqFamily && reqFamily !== "auto" ? reqFamily : normalizeMockPreset(String(bootstrap.options.forge_preset ?? "flux3"))
  const refCount = (Array.isArray(body.reference_file_ids) ? body.reference_file_ids.length : 0) + (Array.isArray(body.reference_images) ? body.reference_images.length : 0)
  const reqMode = String(body.mode ?? "auto").toLowerCase()
  const mode = reqMode && reqMode !== "auto" ? reqMode : family === "fibo" ? "vgl_json" : refCount > 0 ? "i2i" : "t2i"
  const aspectRatio = typeof body.aspect_ratio === "string" && body.aspect_ratio.trim() ? body.aspect_ratio.trim() : null
  const base = rawPrompt.trim()
  const instructions = typeof body.instructions === "string" && body.instructions.trim() ? ` (${body.instructions.trim()})` : ""
  const refNote = refCount > 0 ? (family === "qwen21" || family === "moss" ? ` preserving visual identity from ${Array.from({ length: refCount }, (_, i) => `<image_${i + 1}>`).join(" and ")}` : ` guided by ${Array.from({ length: refCount }, (_, i) => `ref_image_${i}`).join(", ")}`) : ""

  let vglJson: Values | null = null
  let prompt: string
  if (mode === "vgl_json") {
    vglJson = { short_description: base, objects: [{ description: base, location: "center", relationship: "primary subject", relative_size: "large" }], background_setting: "clean studio environment", lighting: { conditions: "balanced studio lighting", direction: "front-left key light", shadows: "soft diffused shadows" }, aesthetics: { composition: aspectRatio ?? "1:1", color_scheme: "natural harmonious palette", mood_atmosphere: "calm and focused" }, style_medium: "photograph" }
    prompt = JSON.stringify(vglJson, null, 2)
  } else if (family === "anima") {
    prompt = `${base}, cinematic lighting, finely detailed textures, crisp focal depth, balanced composition${instructions}`
  } else {
    prompt = `A richly detailed studio-lit photograph of ${base}${aspectRatio ? ` framed for a ${aspectRatio} composition` : ""}${refNote}, captured with crisp micro-contrast, natural material textures, and balanced depth of field.${instructions}`
  }

  return { prompt, original_prompt: rawPrompt, model_family: family, mode, backend: "mock_vlm", used_reference_count: refCount, aspect_ratio: aspectRatio, layout_rows: mode.includes("bbox") ? [{ caption: base, bbox: [0.1, 0.1, 0.9, 0.9] }] : null, vgl_json: vglJson, warnings: [] }
}

// ---------------------------------------------------------------- routes

export const workbenchRoutes: MockRoute[] = [
  route("POST", "/rules/derive", ({ body }) => {
    const req = (body ?? {}) as { core?: Values; scripts?: Record<string, Values>; selected?: string }
    const [core, scripts] = [req.core ?? {}, req.scripts ?? {}]
    return { ...conflictPatch(core, scripts, req.selected), __advice__: mockAdviceFor(String(bootstrap.options.forge_preset ?? "xl"), core, scripts, bootstrap.options as Values) }
  }),

  // Recipes
  route("GET", "/recipes", ({ url }) => {
    const q = (url.searchParams.get("q") ?? "").trim().toLowerCase()
    const [family, tab, tag, cap] = ["model_family", "tab", "tag", "capability"].map((k) => url.searchParams.get(k))
    const items = recipes.filter((r) =>
      (!family || r.model_family === family) && (!tab || r.tab === tab) && (!tag || r.tags.includes(tag)) &&
      (!cap || r.capabilities.includes(cap)) && (!q || `${r.name} ${r.description} ${r.model_family ?? ""} ${r.tags.join(" ")}`.toLowerCase().includes(q)),
    )
    return { items, total: items.length }
  }),
  route("POST", "/recipes", ({ body }) => {
    const b = (body ?? {}) as Partial<Recipe>
    const created = makeRecipe(`recipe-mock-${++recipeSeq}`, { ...b, name: requireRecipeName(b.name) })
    recipes.unshift(created)
    return created
  }),
  route("GET", "/recipes/export", () => ({ version: 1, recipes: structuredClone(recipes) })),
  route("POST", "/recipes/import", ({ body }) => {
    const b = (body ?? {}) as { recipes?: Partial<Recipe>[]; overwrite?: boolean }
    let added = 0, updated = 0, skipped = 0
    const touched: Recipe[] = []
    for (const raw of Array.isArray(b.recipes) ? b.recipes : []) {
      if (!String(raw.name ?? "").trim()) { skipped++; continue }
      const id = raw.id ? String(raw.id) : `recipe-import-${++recipeSeq}`
      const idx = recipes.findIndex((r) => r.id === id)
      const next = makeRecipe(id, raw)
      if (idx >= 0) { if (b.overwrite) { recipes[idx] = next; updated++; touched.push(next) } else skipped++ }
      else { recipes.unshift(next); added++; touched.push(next) }
    }
    return { added, updated, skipped, items: touched }
  }),
  route("GET", "/recipes/:id", ({ params: [id] }) => findOr404(recipes, (r) => r.id === id, `no recipe ${id}`)),
  route("PATCH", "/recipes/:id", ({ params: [id], body }) => {
    const found = findOr404(recipes, (r) => r.id === id, `no recipe ${id}`)
    const patch = (body ?? {}) as Partial<Recipe>
    if (patch.name !== undefined) found.name = requireRecipeName(patch.name, id)
    if (patch.description !== undefined) found.description = String(patch.description)
    if (patch.model_family !== undefined) found.model_family = String(patch.model_family)
    if (patch.capabilities !== undefined) found.capabilities = patch.capabilities.map(String)
    if (patch.tab !== undefined) found.tab = patch.tab
    if (patch.core_patch !== undefined) found.core_patch = patch.core_patch
    if (patch.scripts_patch !== undefined) found.scripts_patch = patch.scripts_patch
    if (patch.tags !== undefined) found.tags = patch.tags.map(String)
    found.updated_at = new Date().toISOString()
    return found
  }),
  route("DELETE", "/recipes/:id", ({ params: [id] }) => (removeOr404(recipes, (r) => r.id === id, `no recipe ${id}`), undefined)),
  route("POST", "/recipes/:id/apply", ({ params: [id], body }) => {
    const recipe = findOr404(recipes, (r) => r.id === id, `no recipe ${id}`)
    const b = (body ?? {}) as { tab?: Recipe["tab"]; core?: Values; scripts?: Record<string, Values>; check_conflicts?: boolean }
    const mergedCore: Values = { ...(b.core ?? {}), ...recipe.core_patch }
    const mergedScripts: Record<string, Values> = structuredClone(b.scripts ?? {})
    const patch: Record<string, unknown> = Object.fromEntries(Object.entries(recipe.core_patch).map(([k, value]) => [`core.${k}`, { value }]))
    for (const [owner, vals] of Object.entries(recipe.scripts_patch)) {
      mergedScripts[owner] = { ...(mergedScripts[owner] ?? {}), ...vals }
      for (const [k, value] of Object.entries(vals)) patch[`${owner}.${k}`] = { value }
    }
    const tab = b.tab ?? recipe.tab
    const conflicts = b.check_conflicts === false || (tab !== "txt2img" && tab !== "img2img") ? {} : conflictPatch(mergedCore, mergedScripts, undefined)
    for (const [target, entry] of Object.entries(conflicts)) {
      if (target.startsWith("__") || !entry || typeof entry !== "object" || !("value" in entry)) continue
      const key = target.includes(".") ? target : `core.${target}`
      if (key in patch) continue
      const [owner, param] = [key.slice(0, key.indexOf(".")), key.slice(key.indexOf(".") + 1)]
      const vals = owner === "core" ? mergedCore : mergedScripts[owner]
      const value = (entry as { value: unknown }).value
      if (!vals || !Object.hasOwn(vals, param) || JSON.stringify(vals[param]) === JSON.stringify(value)) continue
      patch[key] = { value }
      vals[param] = value
    }
    const activeCaps = mockCapabilitiesForPreset(String(bootstrap.options.forge_preset ?? "xl")).capabilities
    const labels = recipe.capabilities.filter((c) => !activeCaps.includes(c)).map((c) => CAPABILITY_LABELS[c] ?? c)
    const template = "Active model lacks required capabilities: {{capabilities}}"
    const warning_notes = labels.length ? [{ message: template, values: { capabilities: labels } }] : []
    return { recipe, tab, patch, core: mergedCore, scripts: mergedScripts, conflicts, warnings: warning_notes.map(() => template.replace("{{capabilities}}", labels.join(", "))), warning_notes }
  }),

  // Chains
  route("GET", "/chains", ({ url }) => {
    const status = url.searchParams.get("status")
    return paginate(status ? chains.filter((c) => c.status === status) : chains, url, 50, 200)
  }),
  route("POST", "/chains/preview", ({ body }) => {
    const b = (body ?? {}) as { stages?: StageSpec[]; model_fingerprint?: string; chain_id?: string; from_stage?: number | null }
    const specs = Array.isArray(b.stages) ? b.stages : []
    if (!specs.length) throw new MockHttpError(422, { detail: "stages must not be empty" })
    return {
      stages: planStages(specs, { modelFingerprint: b.model_fingerprint, chainId: b.chain_id ?? null, fromStage: b.from_stage ?? null }).map(({ spec, index, enabled, hash, name, hit }) => ({
        index, kind: spec.kind, name, enabled, stage_hash: hash, cache_hit: Boolean(hit), cached_outputs: hit ? [...hit.outputs] : [], cached_prompt: hit?.prompt ?? null,
      })),
    }
  }),
  route("GET", "/chains/templates", () => ({ items: templates })),
  route("POST", "/chains/templates", ({ body }) => {
    const b = (body ?? {}) as Partial<ChainTemplate>
    const name = String(b.name ?? "").trim()
    if (!name || !Array.isArray(b.stages) || !b.stages.length) throw new MockHttpError(422, { detail: "template requires name and at least one stage" })
    const now = new Date().toISOString()
    const created: ChainTemplate = { id: `tpl-mock-${++templateSeq}`, name, description: String(b.description ?? ""), model_family: String(b.model_family ?? ""), stages: structuredClone(b.stages), tags: Array.isArray(b.tags) ? b.tags.map(String) : [], created_at: now, updated_at: now }
    templates.unshift(created)
    return created
  }),
  route("GET", "/chains/templates/:id", ({ params: [id] }) => findOr404(templates, (t) => t.id === id, `no chain template ${id}`)),
  route("DELETE", "/chains/templates/:id", ({ params: [id] }) => (removeOr404(templates, (t) => t.id === id, `no chain template ${id}`), undefined)),
  route("POST", "/chains", ({ body, headers }) =>
    idempotent(keyedChains, headers, () => {
      const b = (body ?? {}) as { name?: string; stages?: StageSpec[]; run_now?: boolean; model_fingerprint?: string }
      const specs = Array.isArray(b.stages) ? b.stages : []
      if (!specs.length) throw new MockHttpError(422, { detail: "stages must not be empty" })
      ++chainSeq
      const now = new Date().toISOString()
      const stages = executeMockStages(specs, { modelFingerprint: b.model_fingerprint, chainId: `chain-mock-${chainSeq}` })
      const chain: JobChain = { id: `chain-mock-${chainSeq}`, name: b.name?.trim() || `Pipeline #${chainSeq}`, status: b.run_now === false ? "paused" : "completed", current_stage: stages.length - 1, total_stages: stages.length, stages, created_at: now, updated_at: now, started_at: now, finished_at: b.run_now === false ? null : now, error: null }
      chains.unshift(chain)
      for (const s of stages) if (s.status === "completed" || s.status === "cached") broadcast({ type: "chain.stage_completed", chain_id: chain.id, stage_index: s.index, kind: s.kind, status: s.status, cached: s.cached, output_file_ids: s.output_file_ids })
      broadcast({ type: "chain.updated", chain_id: chain.id, ...structuredClone(chain) })
      return chain
    }),
  ),
  route("GET", "/chains/:id", ({ params: [id] }) => findOr404(chains, (c) => c.id === id, `no chain ${id}`)),
  route("POST", "/chains/:id/rerun", ({ params: [id], body }) => {
    const found = findOr404(chains, (c) => c.id === id, `no chain ${id}`)
    const b = (body ?? {}) as { stages?: StageSpec[]; from_stage?: number | null; force_stages?: number[]; model_fingerprint?: string }
    const now = new Date().toISOString()
    found.stages = executeMockStages(b.stages ?? found.stages, { modelFingerprint: b.model_fingerprint, chainId: found.id, fromStage: b.from_stage ?? null, forceStages: b.force_stages ?? [] })
    Object.assign(found, { total_stages: found.stages.length, current_stage: found.stages.length - 1, status: "completed", updated_at: now, finished_at: now, error: null })
    broadcast({ type: "chain.updated", chain_id: found.id, ...structuredClone(found) })
    return found
  }),
  route("POST", /^\/chains\/([^/]+)\/(pause|resume|cancel)$/, ({ params: [id, action] }) => {
    const found = findOr404(chains, (c) => c.id === id, `no chain ${id}`)
    if (action === "cancel" && ["completed", "failed", "cancelled"].includes(found.status)) throw refused(409, "chain is already {{status}}", { status: found.status })
    found.status = action === "pause" ? "paused" : action === "cancel" ? "cancelled" : "completed"
    found.updated_at = new Date().toISOString()
    broadcast({ type: "chain.updated", chain_id: found.id, ...structuredClone(found) })
    return found
  }),
  route("DELETE", "/chains/:id", ({ params: [id] }) => (removeOr404(chains, (c) => c.id === id, `no chain ${id}`), undefined)),

  // Boards, Lineage & Compare
  route("GET", "/boards", () => ({ items: boards.map(boardResponse) })),
  route("POST", "/boards", ({ body }) => {
    const b = (body ?? {}) as { name?: string; description?: string; color?: string | null }
    const now = new Date().toISOString()
    const created: MockBoard = { id: `board-mock-${++boardSeq}`, name: requireBoardName(b.name), description: String(b.description ?? ""), color: b.color ?? null, file_ids: [], created_at: now, updated_at: now }
    boards.unshift(created)
    boardStoreVersion++
    return boardResponse(created)
  }),
  route("GET", "/boards/:id", ({ params: [id] }) => boardResponse(findOr404(boards, (b) => b.id === id, `no board ${id}`))),
  route("PATCH", "/boards/:id", ({ params: [id], body }) => {
    const found = findOr404(boards, (b) => b.id === id, `no board ${id}`)
    const b = (body ?? {}) as { name?: string; description?: string; color?: string | null }
    if (b.name !== undefined) found.name = requireBoardName(b.name, id)
    if (b.description !== undefined) found.description = String(b.description)
    if (b.color !== undefined) found.color = b.color
    found.updated_at = new Date().toISOString()
    boardStoreVersion++
    return boardResponse(found)
  }),
  route("DELETE", "/boards/:id", ({ params: [id] }) => (removeOr404(boards, (b) => b.id === id, `no board ${id}`), boardStoreVersion++, undefined)),
  route("POST", "/boards/:id/items", ({ params: [id], body }) => {
    const fileIds = Array.isArray((body as { file_ids?: unknown })?.file_ids) ? (body as { file_ids: unknown[] }).file_ids.map(String) : []
    if (!fileIds.length) throw new MockHttpError(422, { detail: "file_ids must not be empty" })
    return mutateBoardItems(id!, (cur) => [...new Set([...cur, ...fileIds])])
  }),
  route("POST", "/boards/:id/items/remove", ({ params: [id], body }) => {
    const drop = new Set(Array.isArray((body as { file_ids?: unknown })?.file_ids) ? (body as { file_ids: unknown[] }).file_ids.map(String) : [])
    return mutateBoardItems(id!, (cur) => cur.filter((fid) => !drop.has(fid)))
  }),
  route("DELETE", "/boards/:id/items/:fileId", ({ params: [id, fileId] }) => (mutateBoardItems(id!, (cur) => cur.filter((fid) => fid !== fileId)), undefined)),
  route("GET", "/gallery/:id/lineage", ({ params: [fileId] }) => {
    const self = lineageNodeFor(fileId!, "self", 0)
    if (!self) throw new MockHttpError(404, { detail: `no output ${fileId}` })
    const m = /^mock-lib(\d+)-(\d+)$/.exec(fileId!)
    const lib = (idx: number, rel: string, depth: number) => (idx >= 0 ? lineageNodeFor(`mock-lib${idx}-${(idx * 37) % 360}`, rel, depth) : null)
    const idx = m ? Number(m[1]) : -1
    return {
      file_id: fileId, item: self,
      ancestors: idx > 0 ? [lib(idx - 1, "init_img", -1)].filter(Boolean) : [],
      siblings: idx >= 0 ? [lib(idx + 2, "sibling", 0)].filter(Boolean) : [],
      descendants: idx >= 0 ? [lib(idx + 1, "upscale", 1)].filter(Boolean) : [],
    }
  }),
  route("POST", "/gallery/compare", ({ body }) => {
    const b = (body ?? {}) as { id_a?: string | null; id_b?: string | null; infotext_a?: string | null; infotext_b?: string | null }
    if (!b.id_a && !b.id_b && !b.infotext_a && !b.infotext_b) throw new MockHttpError(422, { detail: "provide id_a/id_b or infotext_a/infotext_b" })
    const resolveText = (id?: string | null, given?: string | null) => {
      if (!id) return given ?? ""
      const item = findLibraryItem(id)
      if (!item) throw new MockHttpError(404, { detail: `no output ${id}` })
      return given || item.infotext || ""
    }
    const [textA, textB] = [resolveText(b.id_a, b.infotext_a), resolveText(b.id_b, b.infotext_b)]
    const diff = diffInfotext(textA, textB)
    const coerceRows = <T extends { a?: unknown; b?: unknown }>(rows: T[]) => rows.map((r) => ({ ...r, a: coerceCompareScalar((r.a ?? null) as string | null), b: coerceCompareScalar((r.b ?? null) as string | null) }))
    return {
      ...diff, id_a: b.id_a ?? null, id_b: b.id_b ?? null, infotext_a: textA, infotext_b: textB,
      core_diffs: coerceRows(diff.core_diffs), extension_diffs: coerceRows(diff.extension_diffs),
      adopt_a_patch: buildAdoptPatch(diff.adopt_a_patch?.raw_params ?? {}), adopt_b_patch: buildAdoptPatch(diff.adopt_b_patch?.raw_params ?? {}),
    }
  }),

  // Diagnostics, Workers & PUP
  route("GET", "/extensions/diagnostics", () => structuredClone(MOCK_DIAGNOSTICS)),
  route("GET", "/workers", () => ({
    mode: "subprocess", dispatch_active: false, preview: true,
    note: "Preview only: queued jobs still run in-process (worker pool dispatch is inactive).",
    workers: workers.map((w) => ({ ...w, loaded_model: String(bootstrap.options.sd_model_checkpoint ?? w.loaded_model ?? ""), last_heartbeat: new Date().toISOString() })),
    mlx: MOCK_MLX,
  })),
  route("GET", "/workers/:id", ({ params: [id] }) => ({ ...findOr404(workers, (w) => w.worker_id === id, `no worker ${id}`), last_heartbeat: new Date().toISOString() })),
  route("POST", "/workers/:id/restart", ({ params: [id] }) => {
    const w = findOr404(workers, (x) => x.worker_id === id, `no worker ${id}`)
    Object.assign(w, { restarts: w.restarts + 1, uptime_s: 0.1, state: "idle", current_job_id: null, last_heartbeat: new Date().toISOString() })
    return { ok: true, dispatch_active: false, note: null, worker: { ...w } }
  }),
  route("POST", "/prompt-tools/upsample", ({ body }) => mockUpsampleResponse((body ?? {}) as Values)),
]
